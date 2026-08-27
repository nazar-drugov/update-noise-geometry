"""SFT of Qwen2.5-7B on packed 8k tulu-3 with AdamW or Muon -- Moonlight (arXiv:2502.16982) Table 7.

Paper spec (sec 3.5.2), reproduced here for both arms:
  * base model  : Qwen2.5-7B (public pretrained base, NOT the Instruct model)
  * data        : allenai/tulu-3-sft-mixture, packed to 8k sequences (tokenize_tulu_qwen.py)
  * schedule    : cosine decay, 2e-5 -> 2e-6
  * optimizer   : Adam(W) vs Muon -- the only difference between the two runs
  * Muon        : Moonlight eq. (4), update RMS matched to AdamW (muon_moonlight.py), so both arms
                  legitimately run at the paper's single stated LR. Non-matrix parameters
                  (embeddings, lm_head, norms) stay on AdamW at the same lr/wd, per sec 2.2.

Parallelism: FSDP2 (`fully_shard`) over 8 GPUs, one shard group per decoder layer, bf16 compute with
fp32 master weights and fp32 gradient reduction, activation checkpointing, FlashAttention-2.

    torchrun --standalone --nproc_per_node=8 train_sft7b.py \
        --model $MUON_DATA/models/Qwen2.5-7B --data-dir $MUON_DATA/tulu_sft_8k_qwen \
        --optimizer muon --out-dir $MUON_DATA/runs_sft7b/muon
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.checkpoint.state_dict import (StateDictOptions, get_model_state_dict,
                                                     get_state_dict, set_model_state_dict,
                                                     set_state_dict)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_sft import SFTData                                   # noqa: E402  (local copy of sft_1p2b/data_sft.py)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from muon_moonlight import MoonlightMuon                        # noqa: E402


# --------------------------------------------------------------------------------------- data ----
class ResumableSFTData(SFTData):
    """SFTData + the ability to fast-forward past micro-batches already consumed before a restart.

    The order is a pure function of (seed, epoch, rank, world), so skipping is just not reading."""

    def batches(self, skip=0):
        import numpy as np
        i = 0
        for epoch in range(self.epochs):
            order = np.random.default_rng(self.seed + epoch).permutation(self.n)
            order = order[self.rank::self.world][: self.batches_per_epoch * self.mb]
            for b in range(self.batches_per_epoch):
                if i < skip:
                    i += 1
                    continue
                i += 1
                yield self._make(np.sort(order[b * self.mb:(b + 1) * self.mb]))


# --------------------------------------------------------------------------------------- loss ----
def position_ids_from_docids(docids):
    """[B,S] per-token conversation id -> position ids that RESET to 0 at each conversation start.

    This is the whole of `--pack-mask 1`. transformers routes a batch-size-1 forward whose
    position_ids are non-monotonic through `flash_attn_varlen_func` (see
    modeling_flash_attention_utils._is_packed_sequence), so resetting the positions simultaneously

      * confines attention to within each conversation (varlen cu_seqlens = the resets), and
      * gives each conversation RoPE positions starting at 0 instead of its offset in the pack,

    at full FlashAttention-2 speed -- no [S,S] mask is ever materialised. Trailing padding carries its
    own docid, so it becomes a final isolated block that contributes nothing (its labels are -100)."""
    B, S = docids.shape
    ar = torch.arange(S, device=docids.device).expand(B, S)
    change = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=docids.device),
                        docids[:, 1:] != docids[:, :-1]], dim=1)
    starts = torch.cummax(torch.where(change, ar, torch.zeros_like(ar)), dim=1).values
    return ar - starts


def chunked_ce(logits, targets, chunk=4096):
    """Mean cross-entropy over non-masked targets, computed in fp32 in slices.

    logits are bf16 [B,S,V]; upcasting the whole thing to fp32 at 8k x 152k would cost ~5 GB (x2 for
    its gradient). Each slice is re-materialised in backward via activation checkpointing, so only
    the bf16 logits and their gradient are resident."""
    V = logits.size(-1)
    lg, tg = logits.reshape(-1, V), targets.reshape(-1)
    n_sup = (tg != -100).sum()
    total = None
    for i in range(0, tg.numel(), chunk):
        part = checkpoint(_ce_sum, lg[i:i + chunk], tg[i:i + chunk], use_reentrant=False)
        total = part if total is None else total + part
    return total / n_sup.clamp(min=1)


def _ce_sum(lg, tg):
    return F.cross_entropy(lg.float(), tg, ignore_index=-100, reduction="sum")


# -------------------------------------------------------------------------------------- model ----
def reinit_nonpersistent_buffers(model, cfg, device):
    """Re-create buffers that `to_empty()` filled with garbage and the state dict cannot restore.

    Meta-init + to_empty allocates *uninitialised* storage for every tensor, and
    `set_model_state_dict` only writes what is in the checkpoint. Non-persistent buffers are by
    definition absent from the state dict -- for Qwen2 that is the rotary embedding's `inv_freq` and
    `original_inv_freq`. With garbage RoPE frequencies the model still runs and still trains; it just
    emits nonsense (we saw a step-0 loss of 11.3, i.e. ~ln(vocab), from a fully pretrained 7B).
    strict=True cannot catch this, so rebuild them explicitly and report what was rebuilt."""
    persistent = set(model.state_dict().keys())
    stale = [n for n, _ in model.named_buffers() if n not in persistent]
    fresh_cache = {}
    for name in stale:
        mod_path, buf_name = name.rsplit(".", 1)
        mod = model.get_submodule(mod_path)
        if mod_path not in fresh_cache:
            fresh_cache[mod_path] = type(mod)(config=cfg, device=device)
        with torch.no_grad():
            getattr(mod, buf_name).copy_(getattr(fresh_cache[mod_path], buf_name).to(device))
    return stale


def build_sharded_model(path, mesh, rank, ac=True, attn="flash_attention_2"):
    """Meta-init Qwen2.5 from config, shard it, then stream the real weights in from rank 0.

    Loading `from_pretrained` on every rank would materialise 8 x 30 GB of fp32 CPU weights; this
    keeps the full checkpoint on rank 0 only and broadcasts shard-by-shard."""
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(path)
    cfg.use_cache = False
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation=attn)
    if ac:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    model.to_empty(device="cuda")

    full_sd = {}
    if rank == 0:
        src = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, use_safetensors=True)
        full_sd = src.state_dict()
    set_model_state_dict(model, full_sd,
                         options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True,
                                                  cpu_offload=True, strict=True))
    del full_sd
    if rank == 0:
        del src
    stale = reinit_nonpersistent_buffers(model, cfg, torch.device("cuda", torch.cuda.current_device()))
    if rank == 0 and stale:
        print(f"  rebuilt {len(stale)} non-persistent buffers: {stale}", flush=True)
    return model, cfg


def param_groups(model):
    """Moonlight sec 2.2: matrices -> Muon; embeddings, lm_head and norms -> AdamW."""
    mat, other = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (mat if (p.ndim == 2 and "embed_tokens" not in n and "lm_head" not in n) else other).append(p)
    return mat, other


def group_grad_norm(params):
    """Global L2 norm of one parameter group's gradients, computed from the local shards.

    Independent of torch's clip_grad_norm_ (so it also serves as a check on it) and split by group,
    which is what tells you WHERE a large total norm lives -- for Qwen2.5 the lm_head/embedding
    gradients dominate, because the model's hidden states are famously large."""
    from torch.distributed.tensor import DTensor
    t = None
    for p in params:
        if p.grad is None:
            continue
        g = p.grad
        g = g.to_local() if isinstance(g, DTensor) else g          # shards partition the tensor
        s = g.float().pow(2).sum()
        t = s if t is None else t + s
    if t is None:
        return 0.0
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.sqrt())


def lr_at(step, total, warmup, peak, floor, decay="cosine"):
    """Linear warmup over `warmup` steps, then decay from `peak` to `floor`.

    decay="cosine" is the paper's schedule (sec 3.5.2) and the default. decay="linear" is the
    straight-line alternative; both share the same endpoints, so they differ only in the path taken
    between them -- cosine spends longer near the peak, linear longer near the floor."""
    if step < warmup:
        return peak * (step + 1) / warmup
    t = min((step - warmup) / max(1, total - warmup), 1.0)
    if decay == "linear":
        return peak + (floor - peak) * t
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * t))


# -------------------------------------------------------------------------------------- train ----
@torch.no_grad()
def evaluate(model, val, device, max_batches, pack_mask=0):
    """Mean val loss across ALL ranks. Reduces (sum, count) rather than each rank's own mean: with a
    small val split some ranks legitimately get zero batches, and averaging their 0.0 in would
    silently deflate the number (and hide a bad checkpoint from the sanity gate)."""
    # Every rank must run the SAME number of forwards: under FSDP2 a forward is a collective
    # (parameter all-gather), so a rank that runs out of val batches early deadlocks the rest. The
    # val split is not necessarily a multiple of world_size, so agree on the minimum.
    nb = torch.tensor([min(max_batches, val.batches_per_epoch)], device=device)
    if dist.is_initialized():
        dist.all_reduce(nb, op=dist.ReduceOp.MIN)
    max_batches = int(nb.item())
    if max_batches == 0:
        return float("nan")

    model.eval()
    tot, n = 0.0, 0
    for i, (tok, lab, doc) in enumerate(val.batches()):
        if i >= max_batches:
            break
        tok, lab, doc = tok.to(device), lab.to(device), doc.to(device)
        pos = position_ids_from_docids(doc[:, :-1]) if pack_mask else None
        logits = model(input_ids=tok[:, :-1], position_ids=pos).logits
        loss = chunked_ce(logits, lab[:, 1:])
        if torch.isfinite(loss):
            tot += loss.item()
            n += 1
    model.train()
    t = torch.tensor([tot, float(n)], device=device)
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t[0].item() / max(1.0, t[1].item())


def save_ckpt(out_dir, model, optims, step, keep=1):
    """Sharded DCP checkpoint (model + optimizer state) so a 48h-wall job can be continued."""
    import torch.distributed.checkpoint as dcp
    d = os.path.join(out_dir, f"ckpt_step{step}")
    msd, osd = get_state_dict(model, optims)
    dcp.save({"model": msd, "optim": osd, "step": step}, checkpoint_id=d + ".tmp")
    if dist.get_rank() == 0:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.rename(d + ".tmp", d)
        for old in _completed_ckpts(out_dir)[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
    dist.barrier()
    return d


def _completed_ckpts(out_dir):
    """Finished checkpoint dirs, oldest first. Filters the in-progress `.tmp` BEFORE sorting: a
    crash mid-save leaves ckpt_step500.tmp behind, and int("500.tmp") would blow up the sort -- i.e.
    exactly the resume that a crash just made necessary."""
    cands = [p for p in glob.glob(os.path.join(out_dir, "ckpt_step*")) if not p.endswith(".tmp")]
    return sorted(cands, key=lambda p: int(p.rsplit("step", 1)[1]))


def load_ckpt(out_dir, model, optims):
    import torch.distributed.checkpoint as dcp
    cands = _completed_ckpts(out_dir)
    if not cands:
        return 0
    msd, osd = get_state_dict(model, optims)
    state = {"model": msd, "optim": osd, "step": 0}
    dcp.load(state, checkpoint_id=cands[-1])
    set_state_dict(model, optims, model_state_dict=state["model"], optim_state_dict=state["optim"])
    return int(cands[-1].rsplit("step", 1)[1])


def export_hf(model, out_dir, model_path, tag, rank):
    """Consolidate to a plain bf16 HuggingFace directory the eval harness can load directly."""
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        d = os.path.join(out_dir, f"hf_{tag}")
        cfg = AutoConfig.from_pretrained(model_path)
        cfg.use_cache = True
        # Meta-init to skip randomly initialising 7.6B parameters we are about to overwrite (real CPU
        # init of a 7B costs minutes). The non-persistent rotary buffers are left uninitialised by
        # to_empty, so rebuild them -- not because they would be *saved* (save_pretrained serialises
        # state_dict(), which by definition excludes non-persistent buffers, and from_pretrained
        # rebuilds them on load), but so that `m` here is a valid model rather than a booby trap for
        # anyone who later adds a verification forward pass to this function.
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
        m.to_empty(device="cpu")
        m.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=True, assign=True)
        stale = reinit_nonpersistent_buffers(m, cfg, torch.device("cpu"))
        print(f"  export: rebuilt buffers {stale}", flush=True)
        m.save_pretrained(d, safe_serialization=True)
        AutoTokenizer.from_pretrained(model_path).save_pretrained(d)
        print(f"  exported {d}", flush=True)
    dist.barrier()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--optimizer", choices=["adamw", "muon"], required=True)
    ap.add_argument("--lr", type=float, default=2e-5, help="peak LR (paper sec 3.5.2: 2e-5)")
    ap.add_argument("--min-lr", type=float, default=2e-6, help="cosine floor (paper: 2e-6)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--global-batch", type=int, default=64, help="sequences (of 8k) per optim step")
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--decay", choices=["cosine", "linear"], default="cosine",
                    help="post-warmup shape; cosine is the paper's (sec 3.5.2)")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--momentum", type=float, default=0.95, help="Muon momentum (paper sec 2.2)")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop early (0 = full run)")
    ap.add_argument("--sanity-max-loss", type=float, default=6.0,
                    help="abort if the loaded base model's val loss exceeds this (catches a silent "
                         "weight/buffer load failure before wasting a 12h run)")
    ap.add_argument("--no-ac", action="store_true", help="disable activation checkpointing")
    ap.add_argument("--accum-no-sync", action="store_true",
                    help="defer the gradient reduce-scatter to the last micro-batch: ~6%% faster, but "
                         "FSDP2 then holds UNSHARDED fp32 grads (~30 GB/rank for a 7B)")
    ap.add_argument("--pack-mask", type=int, default=0,
                    help="1 = reset position ids per conversation, which also confines attention to "
                         "within a conversation via FA2 varlen (requires --micro-batch 1 and "
                         "flash_attention_2). 0 = naive packing: plain causal over the whole pack")
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.manual_seed(args.seed + rank)
    torch.set_float32_matmul_precision("high")
    os.makedirs(args.out_dir, exist_ok=True)

    mesh = init_device_mesh("cuda", (world,))
    model, cfg = build_sharded_model(args.model, mesh, rank, ac=not args.no_ac, attn=args.attn)
    model.train()

    mat, other = param_groups(model)
    if args.optimizer == "muon":
        optims = [MoonlightMuon(mat, lr=args.lr, momentum=args.momentum, weight_decay=args.wd),
                  torch.optim.AdamW(other, lr=args.lr, betas=tuple(args.betas), eps=args.eps,
                                    weight_decay=args.wd)]
    else:
        optims = [torch.optim.AdamW(mat + other, lr=args.lr, betas=tuple(args.betas), eps=args.eps,
                                    weight_decay=args.wd)]

    if args.pack_mask:
        # transformers only takes the packed/varlen path for batch size 1
        # (modeling_flash_attention_utils._is_packed_sequence), and it needs the FA2 backend.
        assert args.micro_batch == 1, "--pack-mask 1 requires --micro-batch 1"
        assert args.attn == "flash_attention_2", "--pack-mask 1 requires flash_attention_2"
    assert args.global_batch % (args.micro_batch * world) == 0
    grad_accum = args.global_batch // (args.micro_batch * world)
    train = ResumableSFTData(args.data_dir, "train", args.micro_batch, rank, world, args.epochs, args.seed)
    val = ResumableSFTData(args.data_dir, "val", args.micro_batch, rank, world, epochs=1, seed=args.seed)
    total_steps = train.steps(args.global_batch)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(args.warmup_frac * total_steps))
    steps_per_epoch = max(1, total_steps // args.epochs)

    # Sanity gate: a correctly loaded pretrained 7B scores ~1.5-2.5 nats on held-out SFT text. A
    # silent load failure (see reinit_nonpersistent_buffers) scores ~ln(vocab)=11.9. Refuse to burn
    # 12 GPU-hours on a broken model.
    base_loss = evaluate(model, val, device, max_batches=4, pack_mask=args.pack_mask)
    if rank == 0:
        print(f"  pre-SFT val loss of the loaded base model: {base_loss:.4f} "
              f"(must be < {args.sanity_max_loss})", flush=True)
    if math.isfinite(base_loss) and base_loss > args.sanity_max_loss:
        raise RuntimeError(f"base model loss {base_loss:.3f} > {args.sanity_max_loss}: the "
                           f"checkpoint did not load correctly (random-init loss is "
                           f"~{math.log(cfg.vocab_size):.1f})")

    start_step = load_ckpt(args.out_dir, model, optims)
    writer = SummaryWriter(args.out_dir) if rank == 0 else None
    if rank == 0:
        n_mat = sum(p.numel() for p in mat)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"[SFT7B {args.optimizer} lr={args.lr}->{args.min_lr}] model={args.model}\n"
              f"  params {n_all/1e9:.2f}B ({n_mat/1e9:.2f}B on "
              f"{'Muon' if args.optimizer=='muon' else 'AdamW'} matrices, "
              f"{(n_all-n_mat)/1e9:.2f}B on AdamW)\n"
              f"  train_seq={train.n:,} seq_len={train.seq} epochs={args.epochs} "
              f"global_batch={args.global_batch} ({args.global_batch*train.seq/1e6:.2f}M tok/step) "
              f"grad_accum={grad_accum}\n"
              f"  total_steps={total_steps} warmup={warmup} steps/epoch={steps_per_epoch} "
              f"resume_from={start_step} wd={args.wd} clip={args.grad_clip} "
              f"pack_mask={args.pack_mask} decay={args.decay} "
              f"warmup_frac={args.warmup_frac}", flush=True)
        json.dump({**vars(args), "total_steps": total_steps, "warmup": warmup,
                   "grad_accum": grad_accum, "world": world, "train_sequences": train.n,
                   "seq_len": train.seq}, open(os.path.join(args.out_dir, "config.json"), "w"), indent=1)

    data = train.batches(skip=start_step * grad_accum)
    t0 = time.time()
    tok_per_step = args.global_batch * train.seq
    for step in range(start_step, total_steps):
        lr = lr_at(step, total_steps, warmup, args.lr, args.min_lr, args.decay)
        for o in optims:
            for g in o.param_groups:
                g["lr"] = lr
            o.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for micro in range(grad_accum):
            try:
                tok, lab, doc = next(data)
            except StopIteration:                        # data exhausted (rounding) -> stop cleanly
                break
            tok, lab = tok.to(device, non_blocking=True), lab.to(device, non_blocking=True)
            pos = position_ids_from_docids(doc.to(device)[:, :-1]) if args.pack_mask else None
            # Reduce-scatter on EVERY micro-batch (accumulating into the sharded fp32 .grad) rather
            # than only on the last one. Deferring the sync would make FSDP2 accumulate gradients in
            # their UNSHARDED form -- ~30 GB/rank of fp32 for a 7B -- to save ~6% of step time.
            model.set_requires_gradient_sync(True if not args.accum_no_sync
                                             else micro == grad_accum - 1)
            logits = model(input_ids=tok[:, :-1], position_ids=pos).logits
            loss = chunked_ce(logits, lab[:, 1:]) / grad_accum
            loss.backward()
            loss_acc += loss.item()

        logging_step = (step % args.log_every == 0)
        n_mat = group_grad_norm(mat) if logging_step else 0.0
        n_oth = group_grad_norm(other) if logging_step else 0.0
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        gnorm = float(gnorm.full_tensor() if hasattr(gnorm, "full_tensor") else gnorm)
        for o in optims:
            o.step()

        if rank == 0:
            writer.add_scalar("sft/train_loss", loss_acc, step)
            writer.add_scalar("sft/lr", lr, step)
            writer.add_scalar("sft/grad_norm", gnorm, step)
            if logging_step:
                writer.add_scalar("sft/grad_norm_matrices", n_mat, step)
                writer.add_scalar("sft/grad_norm_embed_head_norms", n_oth, step)
                dt = time.time() - t0
                done = step - start_step + 1
                print(f"step {step}/{total_steps} loss {loss_acc:.4f} gnorm {gnorm:.2f} "
                      f"(mat {n_mat:.2f} / emb+head {n_oth:.2f}) lr {lr:.3e} "
                      f"ep {step/steps_per_epoch:.2f} {dt/done:.1f}s/step "
                      f"{tok_per_step*done/dt/1e3:.1f}k tok/s "
                      f"mem {torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)

        if (step + 1) % args.eval_every == 0 or step == total_steps - 1:
            vl = evaluate(model, val, device, args.eval_batches, args.pack_mask)
            if rank == 0:
                writer.add_scalar("sft/val_loss", vl, step)
                print(f"  [val] step {step} sft_val_loss {vl:.4f}", flush=True)

        if args.save_every and (step + 1) % args.save_every == 0 and step != total_steps - 1:
            save_ckpt(args.out_dir, model, optims, step + 1)

        if (step + 1) % steps_per_epoch == 0 and (step + 1) < total_steps:
            export_hf(model, args.out_dir, args.model, f"epoch{(step+1)//steps_per_epoch}", rank)

    export_hf(model, args.out_dir, args.model, "final", rank)
    if rank == 0:
        writer.close()
        print(f"DONE {args.optimizer} in {(time.time()-t0)/3600:.2f}h", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
