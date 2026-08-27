"""Recompute SFT val loss on the FULL held-out split, in a fixed order, from an exported checkpoint.

Why this exists: train_sft7b.py's in-training `evaluate()` scores only the first `--eval-batches`
(default 40) batches of a val loader that is *permuted by `--seed`*. When the split has more batches
per rank than that cap, different seeds score a different SUBSET, and their val losses are not
comparable to each other.

  * Qwen corpora: 203 val sequences / 8 ranks = 25 batches per rank, and min(40, 25) = 25, so every
    batch was always scored. Those logged numbers are already correct and need no recomputation.
  * Llama-2 corpus: 452 / 8 = 56 batches per rank, so only 40 of 56 were scored, seed-dependently.
    That is the ~0.03 offset between seed 0 and seed 1.

This script removes the ambiguity: all sequences, index order, no permutation, single process.

Aggregation is matched to training exactly -- chunked_ce returns a per-batch mean over supervised
tokens, and evaluate() takes an UNWEIGHTED mean of those batch means. Reproducing that (rather than a
token-weighted mean) keeps the numbers on the same scale as the logged ones. The token-weighted mean
is also reported, since it is the more principled quantity if one is starting fresh.

    python recompute_val_loss.py --model <hf_final> --data-dir <corpus> --pack-mask 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_sft7b import chunked_ce, position_ids_from_docids          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--pack-mask", type=int, default=1)
    ap.add_argument("--max-seqs", type=int, default=0, help="0 = all (smoke: e.g. 8)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    meta = json.load(open(f"{args.data_dir}/meta.json"))
    S = meta["seq_len"]
    tok = np.memmap(f"{args.data_dir}/{args.split}_tokens.bin", dtype=np.uint32, mode="r").reshape(-1, S)
    lab = np.memmap(f"{args.data_dir}/{args.split}_labels.bin", dtype=np.int32, mode="r").reshape(-1, S)
    doc = np.memmap(f"{args.data_dir}/{args.split}_docids.bin", dtype=np.uint16, mode="r").reshape(-1, S)
    n = len(tok) if not args.max_seqs else min(args.max_seqs, len(tok))

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="flash_attention_2").to("cuda")
    model.eval()

    tot_mean, n_batch = 0.0, 0            # matches evaluate(): unweighted mean of per-batch means
    tot_sum, tot_sup = 0.0, 0             # token-weighted alternative
    with torch.no_grad():
        for i in range(n):
            t = torch.from_numpy(tok[i].astype(np.int64))[None].cuda()
            l = torch.from_numpy(lab[i].astype(np.int64))[None].cuda()
            d = torch.from_numpy(doc[i].astype(np.int64))[None].cuda()
            pos = position_ids_from_docids(d[:, :-1]) if args.pack_mask else None
            logits = model(input_ids=t[:, :-1], position_ids=pos).logits
            tgt = l[:, 1:]
            loss = chunked_ce(logits, tgt)
            if torch.isfinite(loss):
                sup = int((tgt != -100).sum())
                tot_mean += loss.item()
                n_batch += 1
                tot_sum += loss.item() * sup
                tot_sup += sup
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{n}", flush=True)

    mean_of_means = tot_mean / max(1, n_batch)
    token_weighted = tot_sum / max(1, tot_sup)
    print(json.dumps({"model": args.model, "tag": args.tag, "split": args.split,
                      "sequences_scored": n_batch, "sequences_available": len(tok),
                      "val_loss": round(mean_of_means, 6),
                      "val_loss_token_weighted": round(token_weighted, 6),
                      "supervised_tokens": tot_sup}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
