"""Supervised fine-tuning of a pretrained 1.2B model on packed tulu-3 (Moonlight §3.5.1).

Loads ONLY the model weights from a pretraining checkpoint (fresh optimizer state), fine-tunes for a
fixed number of epochs with an assistant-only masked cross-entropy, a linear-warmup→linear-decay-to-0
LR, and either AdamW or Muon. Used for the 2×2 optimizer-interchangeability matrix (SFT_PLAN.md).

Packing: each 4k sequence holds several conversations.
  --pack-mask 0 (default): plain causal attention over the packed sequence ("naive packing"). The LOSS
      never leaks across conversations (a doc's supervised eot only ever predicts the next doc's BOS,
      which is masked to -100), only attention does — the standard, comparison-valid choice.
  --pack-mask 1: build a block-diagonal causal mask from the docids + reset position ids per doc, so
      there is no cross-conversation attention (passed via FMS SDPAAttentionKwargs `mask`).

    torchrun --standalone --nproc_per_node=8 train_sft.py \
        --init-model $MUON_DATA/runs_1p2b/muon/ckpt_step23042.pt --optimizer muon --lr 4e-4 \
        --data-dir $MUON_DATA/tulu_sft_4k --log-dir runs_sft/muonpre_muonsft_4e-4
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

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pretrain"))
from model import build_model, ARCHS, non_embedding_params
from optimizers import build_optimizers, GRAD_CLIP
from lr_schedule import LinearWarmupLinearDecay
from data_sft import SFTData
from data import ResumableMemmapData


class CPTData:
    """Continued-pretraining data: makes the PT memmap loader look like SFTData to the training loop.
    Yields (tok, lab, doc) where lab=tok -> full-sequence next-token LM loss (NO assistant masking), and
    doc is zeros (pack_mask is forced off in CPT, so doc is unused by forward_kwargs). Loops forever; the
    run length is set by --total-steps, not by the data size."""
    def __init__(self, bin_path, micro_batch, seq_len, rank, world, seed):
        self.inner = ResumableMemmapData(bin_path, micro_batch, seq_len, rank, world, seed=seed)
    def __iter__(self):
        z = None
        for batch in self.inner:            # [micro_batch, seq_len+1] int64 token block
            if z is None or z.shape != batch.shape:
                z = torch.zeros_like(batch)
            yield batch, batch, z


def ddp_setup():
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        torch.cuda.set_device(local)
        return rank, world, local, True
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return 0, 1, 0, False


class _null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def block_mask(docids):
    """[B,S] docids -> [B,1,S,S] boolean additive-style mask: True where attention is ALLOWED
    (same doc AND causal). For FMS SDPAAttentionKwargs `mask` (broadcast over heads)."""
    same = docids[:, :, None] == docids[:, None, :]            # [B,S,S] same conversation
    causal = torch.tril(torch.ones(docids.size(1), docids.size(1),
                                   dtype=torch.bool, device=docids.device))
    return (same & causal)[:, None, :, :]                       # [B,1,S,S]


def position_ids_from_docids(docids):
    """Position ids that reset to 0 at each conversation boundary within the packed sequence."""
    B, S = docids.shape
    ar = torch.arange(S, device=docids.device).expand(B, S)
    # start index of each doc = first position where docid changes
    starts = torch.zeros_like(docids)
    change = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=docids.device),
                        docids[:, 1:] != docids[:, :-1]], dim=1)
    idx = torch.where(change, ar, torch.zeros_like(ar))
    starts = torch.cummax(idx, dim=1).values
    return ar - starts


@torch.no_grad()
def evaluate(fwd, data, device, max_batches, pack_mask):
    fwd.eval()
    tot, n = 0.0, 0
    for i, (tok, lab, doc) in enumerate(iter(data)):
        if i >= max_batches:
            break
        tok, lab, doc = tok.to(device), lab.to(device), doc.to(device)
        inp, tgt = tok[:, :-1], lab[:, 1:]
        kw, pos = forward_kwargs(doc[:, :-1], pack_mask, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = fwd(inp, position_ids=pos, **kw)
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100)
        if torch.isfinite(loss):
            tot += loss.item(); n += 1
    fwd.train()
    return tot / max(1, n)


def forward_kwargs(doc, pack_mask, device):
    if pack_mask:
        return {"attn_name": "sdpa_bidirectional", "mask": block_mask(doc)}, position_ids_from_docids(doc)
    return {"is_causal_mask": True}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", required=True, help="pretraining ckpt; only ckpt['model'] is loaded")
    ap.add_argument("--data-dir", default=None, help="SFT packed-data dir (required unless --cpt)")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--optimizer", choices=["adam", "muon", "coinflip"], required=True)
    ap.add_argument("--muon-prob", type=float, default=0.5,
                    help="coinflip: p(Muon) per step (matched to the pretraining p for a matched SFT)")
    ap.add_argument("--coin-seed", type=int, default=0, help="coinflip: RNG seed for the per-step coin")
    ap.add_argument("--muon-scale", choices=["aspect", "rms"], default="aspect",
                    help="muon only: 'aspect' (default, sqrt(max(1,r/c))) or 'rms' (Moonlight "
                         "0.2*sqrt(max(r,c)), ~8x bigger update -> on AdamW's LR scale)")
    ap.add_argument("--lr", type=float, required=True, help="matrix-group LR (adam: single LR)")
    ap.add_argument("--scalar-lr", type=float, default=5e-5, help="muon: embed/head/norm AdamW LR")
    ap.add_argument("--arch", default="llama_1p2b")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--global-batch", type=int, default=128, help="sequences per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--pack-mask", type=int, default=0, help="1 = block-diagonal doc mask + pos reset")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpt", type=int, default=0,
                    help="1 = continued-pretraining mode: memmap PT data + full-sequence LM loss (no mask) + C4-EN val")
    ap.add_argument("--cpt-train-bin", default=None, help="cpt: uint32 token bin for the continued-PT train data")
    ap.add_argument("--cpt-val-bin", default=None, help="cpt: uint32 token bin for val (C4-EN)")
    ap.add_argument("--total-steps", type=int, default=0,
                    help="override total steps (0 = derive from epochs x data, as SFT does; CPT sets this to 2794)")
    ap.add_argument("--seq-len", type=int, default=4096, help="cpt: sequence length (SFT uses the packed 4k)")
    ap.add_argument("--save-epoch-ckpts", type=int, default=1,
                    help="1 = save per-epoch checkpoints (default); 0 = only sft_final.pt (saves ~2x disk)")
    ap.add_argument("--compile", type=int, default=1)
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(args.seed + rank)
    torch.set_float32_matmul_precision("high")

    model = build_model(None, arch=args.arch).to(device)
    sd = torch.load(args.init_model, map_location=device, weights_only=False)["model"]
    model.load_state_dict(sd)                                   # WEIGHTS ONLY -> fresh optimizer state
    raw = model
    ddp_model = DDP(model, device_ids=[local]) if ddp else model
    fwd = torch.compile(ddp_model) if args.compile else ddp_model

    optims = build_optimizers(raw, args.optimizer, lr=args.lr, scalar_lr=args.scalar_lr,
                              muon_prob=args.muon_prob, coin_seed=args.coin_seed,
                              muon_scale=args.muon_scale)

    assert args.global_batch % (args.micro_batch * world) == 0
    grad_accum = args.global_batch // (args.micro_batch * world)
    if args.cpt:
        assert args.cpt_train_bin and args.cpt_val_bin, "--cpt requires --cpt-train-bin and --cpt-val-bin"
        assert args.total_steps > 0, "--cpt requires an explicit --total-steps (e.g. 2794 to match SFT)"
        args.pack_mask = 0                        # plain causal LM for continued pretraining
        train = CPTData(args.cpt_train_bin, args.micro_batch, args.seq_len, rank, world, args.seed)
        val = CPTData(args.cpt_val_bin, args.micro_batch, args.seq_len, rank, world, args.seed + 12345)
        total_steps = args.total_steps
    else:
        train = SFTData(args.data_dir, "train", args.micro_batch, rank, world, args.epochs, args.seed)
        val = SFTData(args.data_dir, "val", args.micro_batch, rank, world, epochs=1, seed=args.seed)
        total_steps = args.total_steps or train.steps(args.global_batch)
    warmup = max(1, int(args.warmup_frac * total_steps))
    sched = LinearWarmupLinearDecay(optims, warmup, total_steps)

    writer = SummaryWriter(args.log_dir) if rank == 0 else None
    if rank == 0:
        optlabel = args.optimizer + (f"(p={args.muon_prob})" if args.optimizer == "coinflip" else "")
        if args.optimizer == "muon" and args.muon_scale != "aspect":
            optlabel += f"(scale={args.muon_scale})"
        mode = "CPT" if args.cpt else "SFT"
        src = os.path.basename(args.cpt_train_bin) if args.cpt else f"{train.n:,} seq"
        print(f"[{mode} {optlabel} lr={args.lr}] init={os.path.basename(os.path.dirname(args.init_model))} "
              f"data={src} epochs={args.epochs} global_batch={args.global_batch} "
              f"grad_accum={grad_accum} total_steps={total_steps} warmup={warmup} "
              f"pack_mask={args.pack_mask}", flush=True)

    def save(tag):
        if rank != 0:
            return
        p = os.path.join(args.log_dir, f"sft_{tag}.pt")
        torch.save({"model": raw.state_dict(), "init_model": args.init_model,
                    "optimizer": args.optimizer, "muon_prob": args.muon_prob,
                    "muon_scale": args.muon_scale, "lr": args.lr,
                    "arch": args.arch, "epochs": args.epochs, "tag": tag}, p + ".tmp")
        os.replace(p + ".tmp", p)
        print(f"  saved {p}", flush=True)

    data_iter = iter(train)
    steps_per_epoch = total_steps // args.epochs
    t0 = time.time()
    for step in range(total_steps):
        for o in optims:
            o.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for micro in range(grad_accum):
            tok, lab, doc = next(data_iter)
            tok, lab, doc = tok.to(device), lab.to(device), doc.to(device)
            inp, tgt = tok[:, :-1], lab[:, 1:]
            kw, pos = forward_kwargs(doc[:, :-1], args.pack_mask, device)
            sync = (micro == grad_accum - 1) or not ddp
            ctx = ddp_model.no_sync() if (ddp and not sync) else _null()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = fwd(inp, position_ids=pos, **kw)
                    loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1),
                                           ignore_index=-100) / grad_accum
                loss.backward()
            loss_acc += loss.item()
        gnorm = torch.nn.utils.clip_grad_norm_(raw.parameters(), args.grad_clip)
        lrs = sched.current_lrs()
        for o in optims:
            o.step()
        sched.step()

        if rank == 0:
            writer.add_scalar("sft/train_loss", loss_acc, step)
            writer.add_scalar("sft/lr_matrix", list(lrs.values())[0], step)
            writer.add_scalar("sft/grad_norm", float(gnorm), step)
            if step % 20 == 0:
                dt = time.time() - t0
                print(f"step {step}/{total_steps} loss {loss_acc:.4f} gnorm {float(gnorm):.2f} "
                      f"lr {list(lrs.values())[0]:.2e} ep {step/steps_per_epoch:.2f} "
                      f"{(step+1)/max(dt,1e-9):.2f} it/s", flush=True)

        if (step + 1) % args.eval_every == 0 or step == total_steps - 1:
            vl = evaluate(fwd, val, device, args.eval_batches, args.pack_mask)
            if ddp:
                t = torch.tensor([vl], device=device); dist.all_reduce(t, op=dist.ReduceOp.AVG); vl = t.item()
            if rank == 0:
                writer.add_scalar("sft/val_loss", vl, step)
                vlabel = "cpt_val_c4en" if args.cpt else "sft_val_loss"
                print(f"  [val] step {step} {vlabel} {vl:.4f}", flush=True)

        if args.save_epoch_ckpts and (step + 1) % steps_per_epoch == 0:   # end of an epoch
            save(f"epoch{(step+1)//steps_per_epoch}")
    save("final")

    if rank == 0:
        writer.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
