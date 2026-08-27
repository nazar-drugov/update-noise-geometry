"""Compute language-modeling loss on the C4-EN split.

The training corpus is the DCLM/StarCoder/ProofPile mixture, so C4-EN is an OUT-OF-DOMAIN eval.

By default this walks the ENTIRE val bin once (deterministic, order-independent), which is a
stricter number than the 40-batch running eval inside train.py.

    torchrun --standalone --nproc_per_node=8 eval.py \
        --ckpt runs/muon/ckpt_step23042.pt \
        --val-bin $MUON_DATA/c4_tokens_24b/tokens_val.bin
"""
from __future__ import annotations

import argparse
import math
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from model import build_model, ARCHS
from data import ResumableMemmapData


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


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-bin", required=True)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--max-batches", type=int, default=0, help="0 = full val set (one epoch)")
    ap.add_argument("--compile", type=int, default=1)
    args = ap.parse_args()

    rank, world, local, ddp = ddp_setup()
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "llama_1p2b")
    model = build_model(None, arch=arch).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    fwd = torch.compile(model) if args.compile else model

    data = ResumableMemmapData(args.val_bin, args.micro_batch, args.seq_len,
                               rank=rank, world_size=world, seed=0, position=0)
    n = args.max_batches or data.batches_per_epoch
    if rank == 0:
        print(f"ckpt {args.ckpt} (arch={arch}, optimizer={ckpt.get('optimizer')}, "
              f"step={ckpt.get('step')})", flush=True)
        print(f"val {args.val_bin}: {data.n_blocks:,} blocks -> {n:,} batches/rank x {world} ranks "
              f"= {n*args.micro_batch*world*args.seq_len:,} tokens", flush=True)

    it = iter(data)
    total, count = 0.0, 0
    for i in range(n):
        batch = next(it).to(device, non_blocking=True)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = fwd(inp, is_causal_mask=True)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        total += loss.item()
        count += 1
        if rank == 0 and i % 200 == 0:
            print(f"  {i}/{n}  running {total/max(1,count):.4f}", flush=True)

    val = total / max(1, count)
    if ddp:
        t = torch.tensor([val], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.AVG)
        val = t.item()
    if rank == 0:
        print(f"\nc4_en_loss {val:.4f}   perplexity {math.exp(min(val,20)):.3f}", flush=True)
        print("paper @ 1.2B / 1x Chinchilla:  AdamW 2.905   Muon 2.886", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
