"""Train the paper's Llama-1.2B with AdamW or Muon under the paper's conditions.

Paper: "Fantastic Pretraining Optimizers and Where to Find Them" (arXiv:2509.02046v2).

Checkpoint fields for data resume (see data.py for the position <-> data mapping):
    train_seed, train_batch_position    -- micro-batches this rank had yielded from the train stream
    eval_seed,  eval_batch_position     -- ditto for the val stream (advances only in rolling mode)
    train_data_state, eval_data_state   -- full loader state_dicts, incl. a shuffle fingerprint

Launch (8xH100):
    torchrun --standalone --nproc_per_node=8 train.py --optimizer muon --lr 8e-3 \
      --train-bin $MUON_DATA/mix_tokens_24b/tokens_train.bin \
      --val-bin   $MUON_DATA/c4_tokens_24b/tokens_val.bin \
      --total-steps 23042 --log-dir runs/muon
Resume: add --resume auto (picks the latest ckpt in --log-dir).
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from model import build_model, ARCHS, LLAMA_1P2B, non_embedding_params
from optimizers import build_optimizers, set_log_updates, GRAD_CLIP, GLOBAL_BATCH, SEQ_LEN
from lr_schedule import LinearWarmupLinearDecay
from metrics import MatrixLogger, avg_logit_entropy
from data import make_data


def ddp_setup():
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        torch.cuda.set_device(local)
        return rank, world, local, True
    local = 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
    return 0, 1, local, False


def is_main(rank):
    return rank == 0


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@torch.no_grad()
def evaluate(fwd_model, val_data, device, n_batches, mode):
    """Mean CE over `n_batches` micro-batches of the val stream.

    mode='fixed'  : always the first n_batches of val epoch 0 -- identical data at every eval and
                    across resumes, so the eval curve is comparable step-to-step and run-to-run.
    mode='rolling': continue through the val stream; the position is checkpointed so a resumed run
                    picks up where it left off.
    """
    fwd_model.eval()
    saved = val_data.position
    if mode == "fixed":
        val_data.position = 0
    it = iter(val_data)
    total, count = 0.0, 0
    for _ in range(n_batches):
        batch = next(it).to(device, non_blocking=True)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = fwd_model(inp, is_causal_mask=True)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        total += loss.item()
        count += 1
    if mode == "fixed":
        val_data.position = saved  # eval must not perturb the resumable state
    fwd_model.train()
    return total / max(1, count)


def _opt_state_dict(opt):
    """Optimizer state_dict minus the transient 'last_update' logging tensors.

    Copies the inner per-param dicts: torch's state_dict() hands back the *live* state objects, so
    popping in place would delete the optimizer's own entries.
    """
    sd = opt.state_dict()
    sd["state"] = {k: {kk: vv for kk, vv in v.items() if kk != "last_update"}
                   for k, v in sd.get("state", {}).items()}
    return sd


def save_checkpoint(path, raw_model, optims, sched, step, args, train_data, val_data, keep, protect=()):
    tmp = path + ".tmp"
    torch.save({
        "model": raw_model.state_dict(),
        # AdamW: step/m/v.  Muon: momentum buffer.  Everything needed to resume the update rule.
        "optims": [_opt_state_dict(o) for o in optims],
        "sched_step": sched.step_num,
        "step": step,
        # --- exact data resume ---
        "train_data_state": train_data.state_dict(),
        "eval_data_state": val_data.state_dict(),
        "train_seed": train_data.state_dict()["seed"],
        "train_batch_position": train_data.state_dict()["position"],
        "eval_seed": val_data.state_dict()["seed"],
        "eval_batch_position": val_data.state_dict()["position"],
        # --- rng (model has no dropout today; kept so future stochastic ops resume cleanly) ---
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng_state": np.random.get_state(),
        "optimizer": args.optimizer,
        "arch": args.arch,
        "config": {"total_steps": args.total_steps, "warmup": sched.warmup,
                   "global_batch": args.global_batch, "micro_batch": args.micro_batch,
                   "seq_len": args.seq_len, "lr": args.lr, "eval_mode": args.eval_mode,
                   "grad_clip": args.grad_clip, "scalar_lr": args.scalar_lr,
                   "scalar_eps": args.scalar_eps, "normuon_scale": args.normuon_scale,
                   "normuon_moment": args.normuon_moment, "weight_decay": args.weight_decay,
                   "muon_scale": args.muon_scale},
    }, tmp)
    os.replace(tmp, path)  # atomic: never leave a half-written checkpoint
    cks = sorted(glob.glob(os.path.join(os.path.dirname(path), "ckpt_step*.pt")),
                 key=lambda p: int("".join(filter(str.isdigit, os.path.basename(p)))))
    protect = set(protect)
    def ckstep(p):
        return int("".join(filter(str.isdigit, os.path.basename(p))))
    for old in (cks[:-keep] if keep > 0 else []):
        if ckstep(old) in protect:            # never prune an explicit --ckpt-at (nx-ladder) checkpoint
            continue
        try:
            os.remove(old)
        except OSError:
            pass


def find_latest_ckpt(log_dir):
    cks = glob.glob(os.path.join(log_dir, "ckpt_step*.pt"))
    return max(cks, key=lambda p: int("".join(filter(str.isdigit, os.path.basename(p))))) if cks else None


def load_checkpoint(path, raw_model, optims, sched, train_data, val_data, device, rank):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt["model"])
    for opt, osd in zip(optims, ckpt["optims"]):
        opt.load_state_dict(osd)
    sched.step_num = ckpt["sched_step"]
    sched.set_lr(sched.step_num)
    # raises DataStateMismatch if anything that determines the shuffle has changed
    train_data.load_state_dict(ckpt["train_data_state"])
    val_data.load_state_dict(ckpt["eval_data_state"])
    if ckpt.get("torch_rng_state") is not None:
        torch.set_rng_state(ckpt["torch_rng_state"].cpu().to(torch.uint8))
    if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
        except Exception:
            pass  # world size changed; CUDA rng is unused by this model anyway
    if ckpt.get("numpy_rng_state") is not None:
        np.random.set_state(ckpt["numpy_rng_state"])
    return ckpt["step"]  # next step index to run


def global_weight_norm(model):
    return math.sqrt(sum(float(p.detach().float().pow(2).sum()) for p in model.parameters()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer",
                    choices=["adam", "muon", "muon_headwise", "muon_shadow", "normuon", "coinflip", "coinflip_anneal"],
                    required=True)
    ap.add_argument("--lr", type=float, default=None,
                    help="override the matrix LR (adam/coinflip: the single shared LR). "
                         "Paper 1x: adam 2e-3, muon 8e-3; coinflip anchors to adam's 2e-3")
    ap.add_argument("--muon-prob", type=float, default=0.5,
                    help="coinflip only: p(Muon) per step. Ignored by coinflip_anneal, which "
                         "linearly anneals p from 1.0 to 0.0 over --total-steps")
    ap.add_argument("--coin-seed", type=int, default=0,
                    help="coinflip only: seed for the shared per-step coin (same on every rank)")
    ap.add_argument("--normuon-moment", choices=["row", "coord"], default="row",
                    help="normuon only: 'row' = NorMuon as published ([m,1] per-neuron second moment; "
                         "a left diagonal scaling, preserves the whitened row space). 'coord' = true "
                         "per-coordinate [m,n] EMA (Adam-style Hadamard division; does NOT preserve the "
                         "spectrum -- reduces to sign(O) at t=1). See COORDMUON_PLAN.md.")
    ap.add_argument("--normuon-scale", choices=["aspect", "rms"], default="aspect",
                    help="normuon only: 'aspect' (released code; ||update||_F == Muon's, so Muon's LR "
                         "scale) or 'rms' (paper Alg.1; absolute RMS 0.2, so AdamW's LR scale). "
                         "They need DIFFERENT learning rates -- --lr is required for normuon.")
    ap.add_argument("--muon-scale", choices=["aspect", "rms"], default="aspect",
                    help="muon only: update scaling. 'aspect' (default, paper Alg.8) = sqrt(max(1,r/c)); "
                         "'rms' (Moonlight) = 0.2*sqrt(max(r,c)), ~8x bigger update -> needs ~8x lower LR "
                         "(std-Muon 4e-3 -> ~5e-4). Sweep --lr; the two are not a global rescale.")
    ap.add_argument("--arch", choices=sorted(ARCHS), default="llama_1p2b")
    ap.add_argument("--data", choices=["synthetic", "memmap"], default="memmap")
    ap.add_argument("--train-bin", default=None)
    ap.add_argument("--val-bin", default=None)
    ap.add_argument("--total-steps", type=int, default=23042, help="1x Chinchilla for llama_1p2b")
    ap.add_argument("--warmup", type=int, default=None, help="default: 2000 (adam) / 0 (muon)")
    # These three are constant at 1.2B but are RE-SWEPT at other scales/budgets, so they must be
    # settable per run. Defaults reproduce the 1.2B runs exactly.
    ap.add_argument("--grad-clip", type=float, default=GRAD_CLIP,
                    help="global grad-norm clip. Paper: 2 at 1.2B; 1 at 520M (except Muon @2x, which is 2)")
    ap.add_argument("--scalar-lr", type=float, default=None,
                    help="muon only: LR for the embed/head/norm AdamW group (paper's eta_adam). "
                         "1.2B 1.2e-3; 520M 2.4e-3 @1x, 1.2e-3 @2x")
    ap.add_argument("--scalar-eps", type=float, default=None,
                    help="muon only: eps for the scalar AdamW group. 1.2B 1e-15; 520M 1e-25")
    ap.add_argument("--weight-decay", type=float, default=None,
                    help="override matrix-group weight decay (adam: all params). Paper 520M: 0.2 at "
                         "1x/2x, 0.1 at 4x/8x. Default None = optimizer's built-in (adam 0.2, muon 0.1)")
    ap.add_argument("--global-batch", type=int, default=GLOBAL_BATCH)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--log-matrix-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250,
                    help="cheap --eval-batches monitor eval. 0 disables it (use --full-eval-every alone)")
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--eval-mode", choices=["fixed", "rolling"], default="fixed",
                    help="fixed: same val batches every eval (comparable curves). "
                         "rolling: walk the val stream; position is checkpointed either way.")
    ap.add_argument("--full-eval-every", type=int, default=1000,
                    help="also run a FULL val-set pass this often (0=off). Measured on 8xH100: a full "
                         "pass is ~50s, so every 1000 steps costs ~1.3-1.5%% of run time. The in-loop "
                         "--eval-batches eval is a cheap biased monitor; this one is the real number.")
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--ckpt-at", default="", help="comma-separated extra steps to checkpoint at, in "
                    "addition to --ckpt-every (e.g. the nx-Chinchilla marks). These are never pruned.")
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--resume", default=None, help="path to ckpt_*.pt, or 'auto'")
    ap.add_argument("--nlayers", type=int, default=None, help="shrink model for smoke test")
    ap.add_argument("--vocab", type=int, default=None, help="shrink vocab for smoke test")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=None, help="default: --seed (train) / --seed+12345 (val)")
    args = ap.parse_args()
    ckpt_at = {int(s) for s in args.ckpt_at.split(",") if s.strip()}   # extra steps to checkpoint at

    rank, world, local, ddp = ddp_setup()
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(args.seed + rank)
    torch.set_float32_matmul_precision("high")

    # ---- model (params fp32, activations bf16) ----
    overrides = {}
    if args.nlayers:
        overrides["nlayers"] = args.nlayers
    if args.vocab:
        overrides["src_vocab_size"] = args.vocab
    model = build_model(overrides or None, arch=args.arch).to(device)
    raw_model = model
    ddp_model = DDP(model, device_ids=[local]) if ddp else model
    fwd_model = torch.compile(ddp_model) if args.compile else ddp_model

    optims = build_optimizers(raw_model, args.optimizer, lr=args.lr, total_steps=args.total_steps,
                              scalar_lr=args.scalar_lr, scalar_eps=args.scalar_eps,
                              muon_prob=args.muon_prob, coin_seed=args.coin_seed,
                              normuon_scale=args.normuon_scale,
                              normuon_moment=args.normuon_moment,
                              weight_decay=args.weight_decay,
                              muon_scale=args.muon_scale)
    # Muon (warmup 0, Table 172) vs everything on AdamW's LR scale (warmup 2000, Table 160). The
    # coinflip arms are RMS-matched onto AdamW's LR, and their Adam arm has the usual cold-v problem,
    # so they take AdamW's warmup.
    warmup = args.warmup if args.warmup is not None else (0 if args.optimizer in ("muon", "normuon") else 2000)
    sched = LinearWarmupLinearDecay(optims, warmup, args.total_steps)
    coin_opt = next((o for o in optims if hasattr(o, "p_muon")), None)

    assert args.global_batch % (args.micro_batch * world) == 0, \
        "global_batch must be divisible by micro_batch * world_size"
    grad_accum = args.global_batch // (args.micro_batch * world)
    vocab = args.vocab or ARCHS[args.arch]["src_vocab_size"]

    # ---- dataloaders: stream is a pure function of (seed, position) ----
    train_seed = args.data_seed if args.data_seed is not None else args.seed
    eval_seed = (args.data_seed + 12345) if args.data_seed is not None else args.seed + 12345
    mk = lambda split, seed: make_data(
        args.data, vocab_size=vocab, micro_batch=args.micro_batch, seq_len=args.seq_len,
        rank=rank, world_size=world, train_bin=args.train_bin, val_bin=args.val_bin,
        split=split, seed=seed, position=0)
    train_data = mk("train", train_seed)
    val_data = mk("val", eval_seed)

    # ---- resume: model + optimizer + scheduler + BOTH dataloader positions ----
    start_step = 0
    resume_path = args.resume
    if resume_path == "auto":
        resume_path = find_latest_ckpt(args.log_dir)
    if resume_path:
        start_step = load_checkpoint(resume_path, raw_model, optims, sched,
                                     train_data, val_data, device, rank)
        if is_main(rank):
            print(f"resumed {resume_path} @ step {start_step} | "
                  f"train_batch_position={train_data.position:,} "
                  f"(epoch {train_data.epoch():.3f}, {train_data.tokens_consumed():,} tok/rank) | "
                  f"eval_batch_position={val_data.position:,}", flush=True)

    train_iter, tokens_per_step = iter(train_data), args.global_batch * args.seq_len
    writer = SummaryWriter(args.log_dir) if is_main(rank) else None
    mlogger = MatrixLogger(raw_model, writer) if is_main(rank) else None

    if is_main(rank):
        ne = non_embedding_params(raw_model)
        tot = sum(p.numel() for p in raw_model.parameters())
        coin_desc = ""
        if args.optimizer == "normuon":
            coin_desc = f" normuon_scale={args.normuon_scale} moment={args.normuon_moment}"
        if args.optimizer == "muon" and args.muon_scale != "aspect":
            coin_desc = f" muon_scale={args.muon_scale}"
        if coin_opt is not None:
            coin_desc = (" coin=anneal(1.0->0.0)" if args.optimizer == "coinflip_anneal"
                         else f" coin=p{args.muon_prob}")
            coin_desc += f" shared_lr={optims[0].param_groups[0]['base_lr']:.1e}"
        print(f"[{args.optimizer}/{args.arch}] total={tot/1e9:.3f}B non_embed={ne/1e9:.3f}B "
              f"grad_accum={grad_accum} tokens/step={tokens_per_step:,} "
              f"total_steps={args.total_steps} warmup={warmup} clip={args.grad_clip}{coin_desc} "
              f"budget={args.total_steps*tokens_per_step/1e9:.3f}B tok "
              # Chinchilla-optimal is 20 tokens per non-embedding param, so the MULTIPLE is
              # (tokens/param)/20. Printing tokens/param and calling it "x Chinchilla" reads as 20x
              # when it is actually 1x.
              f"({args.total_steps*tokens_per_step/ne:.1f} tok/param = "
              f"{args.total_steps*tokens_per_step/(20*ne):.2f}x Chinchilla)", flush=True)

    t0 = time.time()
    for step in range(start_step, args.total_steps):
        for opt in optims:
            opt.zero_grad(set_to_none=True)

        loss_accum = 0.0
        for micro in range(grad_accum):
            batch = next(train_iter).to(device, non_blocking=True)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            sync = (micro == grad_accum - 1) or not ddp
            ctx = ddp_model.no_sync() if (ddp and not sync) else _nullctx()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = fwd_model(inp, is_causal_mask=True)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                           tgt.reshape(-1)) / grad_accum
                loss.backward()
            loss_accum += loss.item()

        step_entropy = avg_logit_entropy(logits) if is_main(rank) else None

        is_log = is_main(rank) and (step % args.log_matrix_every == 0)
        if is_log:
            mlogger.log_grad(step)
            mlogger.log_input_embeddings(raw_model.base_model.embedding, inp, step)
            mlogger.log_layer_activations(raw_model, inp, step)
        set_log_updates(optims, step % args.log_matrix_every == 0)

        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        lrs = sched.current_lrs()
        for opt in optims:
            opt.step()
        if is_log:
            mlogger.log_param_and_update(optims, step)
        set_log_updates(optims, False)
        sched.step()

        if is_main(rank):
            writer.add_scalar("train/loss", loss_accum, step)
            writer.add_scalar("train/logit_entropy", step_entropy, step)
            for name, lr in lrs.items():
                writer.add_scalar(f"lr/{name}", lr, step)
            writer.add_scalar("grad_norm/global", float(grad_norm), step)
            writer.add_scalar("tokens", (step + 1) * tokens_per_step, step)
            writer.add_scalar("data/train_batch_position", train_data.position, step)
            writer.add_scalar("data/train_epoch", train_data.epoch(), step)
            if coin_opt is not None:
                # p_muon: the scheduled probability (the anneal ramp lives here).
                # muon_frac: the realized cumulative fraction -- this is how we confirm the coin
                # actually annealed rather than silently sticking at its initial p.
                writer.add_scalar("coin/p_muon", coin_opt.last_prob, step)
                writer.add_scalar("coin/muon_frac", coin_opt.muon_frac(), step)
            if step % args.log_matrix_every == 0:
                writer.add_scalar("weight_norm/global", global_weight_norm(raw_model), step)
            if step % 20 == 0:
                tps = (step + 1 - start_step) * tokens_per_step / max(time.time() - t0, 1e-9)
                print(f"step {step} loss {loss_accum:.4f} gnorm {float(grad_norm):.3f} "
                      f"lr {list(lrs.values())} {tps/1e3:.1f}k tok/s", flush=True)

        if args.eval_every and ((step + 1) % args.eval_every == 0 or step == args.total_steps - 1):
            val_loss = evaluate(fwd_model, val_data, device, args.eval_batches, args.eval_mode)
            if ddp:
                t = torch.tensor([val_loss], device=device)
                dist.all_reduce(t, op=dist.ReduceOp.AVG)
                val_loss = t.item()
            if is_main(rank):
                writer.add_scalar("eval/c4_en_loss", val_loss, step)
                writer.add_scalar("eval/perplexity", math.exp(min(val_loss, 20)), step)
                print(f"  [eval] step {step} c4_en_loss {val_loss:.4f}", flush=True)

        # Full val pass: unbiased and noise-free, unlike the --eval-batches window above. Always
        # 'fixed' so it neither consumes nor perturbs the rolling val position.
        if args.full_eval_every and ((step + 1) % args.full_eval_every == 0 or step == args.total_steps - 1):
            full_loss = evaluate(fwd_model, val_data, device, val_data.batches_per_epoch, "fixed")
            if ddp:
                t = torch.tensor([full_loss], device=device)
                dist.all_reduce(t, op=dist.ReduceOp.AVG)
                full_loss = t.item()
            if is_main(rank):
                writer.add_scalar("eval/c4_en_loss_full", full_loss, step)
                writer.add_scalar("eval/perplexity_full", math.exp(min(full_loss, 20)), step)
                print(f"  [full-eval] step {step} c4_en_loss_full {full_loss:.4f} "
                      f"({val_data.batches_per_epoch} batches/rank)", flush=True)

        if (step + 1) % args.ckpt_every == 0 or (step + 1) in ckpt_at or step == args.total_steps - 1:
            if is_main(rank):
                ck = os.path.join(args.log_dir, f"ckpt_step{step+1}.pt")
                save_checkpoint(ck, raw_model, optims, sched, step + 1, args,
                                train_data, val_data, args.keep_ckpts, protect=ckpt_at)
                print(f"  saved {ck} (train_batch_position={train_data.position:,})", flush=True)
            if ddp:
                dist.barrier()

    if is_main(rank):
        writer.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
