"""Stage 2 of the deduped 24.5B C4-EN rebuild: build the final clean dataset by
document-level global dedup over [existing c4_tokens_14b] + [raw new shards from Stage 1].

Documents are recovered from each flat uint32 stream by eos (128001) delimiters; each real doc
starts with bos (128000). At worker-shard concatenation boundaries the existing bin has a few
records where a truncated tail (no bos) precedes the next doc's bos -- we drop the tail by
starting each recovered doc at its first bos. A bin's final truncated doc (no eos) is dropped.
Each new shard file is zero-padded past its written frontier, so we read only the first
`limit` tokens of it (from Stage 1's manifest.json).

Dedup key = hash of the doc's raw bytes. TRAIN is built first (existing docs in order, then new
shards) until --train-tokens, trimming the final doc to land exactly on target. VAL is built
next, skipping any doc already in TRAIN (so val is disjoint from train) plus its own dups.

Guarantees: zero duplicate documents within train, within val, and across train/val.

    python dedup_build.py \
        --old-dir  $MUON_DATA/c4_tokens_14b \
        --manifest $MUON_DATA/c4_24b_build/raw/manifest.json \
        --out-dir  $MUON_DATA/c4_tokens_24b \
        --train-tokens 24_500_000_000 --val-tokens 50_000_000
"""
from __future__ import annotations

import argparse
import json
import os
import time
import numpy as np

EOS = 128001
BOS = 128000
CHUNK = 200_000_000


def iter_docs(path, limit=None, chunk=CHUNK):
    """Yield each clean document (np.uint32, bos..eos) from the first `limit` tokens of a bin."""
    if not path or not os.path.exists(path):
        return
    arr = np.memmap(path, dtype=np.uint32, mode="r")
    N = len(arr) if limit is None else min(limit, len(arr))
    carry = np.empty(0, dtype=np.uint32)
    pos = 0
    while pos < N:
        end = min(pos + chunk, N)
        buf = np.asarray(arr[pos:end], dtype=np.uint32)
        if carry.size:
            buf = np.concatenate((carry, buf))
        eos_idx = np.flatnonzero(buf == EOS)
        prev = 0
        for e in eos_idx:
            rec = buf[prev:e + 1]
            prev = e + 1
            b = np.flatnonzero(rec == BOS)
            if b.size == 0:
                continue
            yield rec[b[0]:]
        carry = buf[prev:].copy()
        pos = end


class Sink:
    def __init__(self, out_path, target, seen):
        self.out = open(out_path, "wb")
        self.target, self.seen = target, seen
        self.written = self.docs = self.skipped = 0

    def add(self, doc):
        h = hash(doc.tobytes())
        if h in self.seen:
            self.skipped += 1
            return False
        self.seen.add(h)
        remaining = self.target - self.written
        if len(doc) >= remaining:
            self.out.write(np.asarray(doc[:remaining], dtype=np.uint32).tobytes())
            self.written += remaining
            self.docs += 1
            return True
        self.out.write(doc.tobytes())
        self.written += len(doc)
        self.docs += 1
        return False

    def close(self):
        self.out.close()


def build(name, sources, out_path, target, seen):
    t0 = time.time()
    sink = Sink(out_path, target, seen)
    done = False
    for label, path, limit in sources:
        if done:
            break
        n0 = sink.written
        for doc in iter_docs(path, limit):
            if sink.add(doc):
                done = True
                break
        print(f"  [{name}] {label}: total={sink.written:,} docs={sink.docs:,} "
              f"skipped={sink.skipped:,} (+{sink.written-n0:,}) {time.time()-t0:.0f}s", flush=True)
    sink.close()
    print(f"[{name}] {'REACHED TARGET' if done else 'SHORT OF TARGET!'}: "
          f"{sink.written:,}/{target:,} tok, {sink.docs:,} docs, {sink.skipped:,} dups skipped", flush=True)
    return sink.written, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-tokens", type=int, default=24_500_000_000)
    ap.add_argument("--val-tokens", type=int, default=50_000_000)
    args = ap.parse_args()

    out = os.path.abspath(args.out_dir)
    assert "c4_tokens_14b" not in out, "refusing to write into the existing corpus dir"
    assert os.path.abspath(args.old_dir) != out
    os.makedirs(out, exist_ok=True)
    man = json.load(open(args.manifest))

    train_sources = [("existing", os.path.join(args.old_dir, "tokens_train.bin"), None)]
    train_sources += [(f"new:{os.path.basename(p)}", p, c) for p, c in man["train"]]
    val_sources = [("existing", os.path.join(args.old_dir, "tokens_val.bin"), None)]
    val_sources += [(f"new:{os.path.basename(p)}", p, c) for p, c in man["val"]]

    seen = set()  # shared: guarantees val disjoint from train
    print("=== TRAIN ===", flush=True)
    tw, td = build("train", train_sources, os.path.join(out, "tokens_train.bin"), args.train_tokens, seen)
    print("=== VAL (disjoint from train) ===", flush=True)
    vw, vd = build("val", val_sources, os.path.join(out, "tokens_val.bin"), args.val_tokens, seen)

    print(f"\nDONE. train {tw:,} tok, val {vw:,} tok -> {out}", flush=True)
    if not (td and vd):
        print("WARNING: a split fell short -- Stage 1 needs more raw tokens.", flush=True)


if __name__ == "__main__":
    main()
