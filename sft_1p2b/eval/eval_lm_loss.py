"""Offline held-out LM loss for a checkpoint on a token bin. Full-sequence next-token CE (plain causal),
matching train.py / train_sft.py CPT-mode loss. Used to score the CPT experiment's checkpoints on the
in-distribution mixture-val (CPT_RESULTS.md). Works for both PT ckpts and SFT/CPT ckpts (both store
ckpt['model'] + ckpt['arch'])."""
import argparse, os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "pretrain"))  # model.py / data.py
from model import build_model
from data import ResumableMemmapData

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--val-bin", required=True)
ap.add_argument("--batches", type=int, default=800)
ap.add_argument("--micro-batch", type=int, default=8)
ap.add_argument("--seq-len", type=int, default=4096)
ap.add_argument("--label", default=None)
args = ap.parse_args()

dev = "cuda"
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
arch = ck.get("arch", "llama_1p2b")
model = build_model(None, arch=arch).to(dev).eval()
model.load_state_dict(ck["model"])
data = ResumableMemmapData(args.val_bin, args.micro_batch, args.seq_len, 0, 1, seed=0)
it = iter(data)
tot, n = 0.0, 0
with torch.no_grad():
    for _ in range(args.batches):
        batch = next(it).to(dev)                 # [mb, seq_len+1] int64
        inp, tgt = batch[:, :-1], batch[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(inp, position_ids=None, is_causal_mask=True)
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1))
        if torch.isfinite(loss):
            tot += loss.item(); n += 1
lab = args.label or os.path.basename(os.path.dirname(args.ckpt))
print(f"MIXVAL {lab} mix_val_loss {tot/n:.4f}  ({n}x{args.micro_batch}x{args.seq_len} = {n*args.micro_batch*args.seq_len/1e6:.0f}M tok)", flush=True)
