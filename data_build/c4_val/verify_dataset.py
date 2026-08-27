"""Verify the final deduped dataset: 0 duplicate docs in train, 0 in val, train/val disjoint,
correct token counts, and clean bos..eos structure. Exit non-zero on any failure."""
from __future__ import annotations

import argparse
import os
import sys
import numpy as np
import dedup_build as db


def scan(path):
    seen = set()
    ndoc = dup = ntok = bad = 0
    for d in db.iter_docs(path):
        ndoc += 1
        ntok += len(d)
        if d[0] != db.BOS or d[-1] != db.EOS:
            bad += 1
        h = hash(d.tobytes())
        if h in seen:
            dup += 1
        else:
            seen.add(h)
    total = len(np.memmap(path, dtype=np.uint32, mode="r")) if os.path.exists(path) else 0
    return dict(docs=ndoc, dup=dup, tok=ntok, bad=bad, total=total, seen=seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-tokens", type=int, default=24_500_000_000)
    ap.add_argument("--val-tokens", type=int, default=50_000_000)
    args = ap.parse_args()

    tr = os.path.join(args.out_dir, "tokens_train.bin")
    va = os.path.join(args.out_dir, "tokens_val.bin")

    print("scanning train ...", flush=True)
    t = scan(tr)
    print(f"  train: total={t['total']:,} tok | docs={t['docs']:,} | dup_docs={t['dup']} | "
          f"non-delimited={t['bad']}", flush=True)
    print("scanning val ...", flush=True)
    v = scan(va)
    print(f"  val:   total={v['total']:,} tok | docs={v['docs']:,} | dup_docs={v['dup']} | "
          f"non-delimited={v['bad']}", flush=True)

    overlap = len(t["seen"] & v["seen"])
    print(f"  train/val shared docs: {overlap}", flush=True)

    ok = True
    def check(cond, msg):
        nonlocal ok
        print(("  PASS " if cond else "  FAIL ") + msg, flush=True)
        ok = ok and cond

    check(t["dup"] == 0, "train has 0 duplicate docs")
    check(v["dup"] == 0, "val has 0 duplicate docs")
    check(overlap == 0, "train and val are disjoint")
    check(t["bad"] == 0 and v["bad"] == 0, "all docs are bos..eos delimited")
    check(abs(t["total"] - args.train_tokens) <= 2000, f"train ~= {args.train_tokens:,} tokens")
    check(abs(v["total"] - args.val_tokens) <= 2000, f"val ~= {args.val_tokens:,} tokens")

    print("VERIFY:", "ALL PASS" if ok else "FAILURES PRESENT", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
