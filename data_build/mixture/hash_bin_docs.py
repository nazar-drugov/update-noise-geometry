"""Compute stable content hashes of every document in an assembled mixture bin.

Emits a .npy uint64 array of blake2b(doc.tobytes()) for each bos..eos document, matching
assemble_mixture.stable_hash exactly. Feed the result to `assemble_mixture.py --exclude-hashes` so a
newly-assembled delta is provably DISJOINT from this corpus (no repeated documents) — used to extend
the 90B mixture to 193B by concatenating a disjoint ~103B delta (see TRAINING_PLAN_1P2B_8X.md).

Documents are parsed exactly as assemble_mixture.iter_docs wrote them: split on EOS, trim to the first
BOS, hash the bos..eos token array's bytes.

    python hash_bin_docs.py --bin $MUON_DATA/mix_tokens_90b/tokens_train.bin --out $MUON_DATA/mix_90b_dochashes.npy
"""
from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np

EOS = 128001
BOS = 128000
CHUNK = 100_000_000


def stable_hash(b):
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--assert-unique", action="store_true",
                    help="exit nonzero if any document is duplicated (unique hashes < total docs)")
    args = ap.parse_args()

    arr = np.memmap(args.bin, dtype=np.uint32, mode="r")
    N = len(arr)
    hashes = set()
    carry = np.empty(0, dtype=np.uint32)
    pos = 0
    t0 = time.time()
    ndocs = 0
    while pos < N:
        end = min(pos + CHUNK, N)
        buf = np.asarray(arr[pos:end], dtype=np.uint32)
        if carry.size:
            buf = np.concatenate((carry, buf))
        eos_idx = np.flatnonzero(buf == EOS)
        prev = 0
        for e in eos_idx:
            rec = buf[prev:e + 1]
            prev = e + 1
            b = np.flatnonzero(rec == BOS)
            if b.size:
                hashes.add(stable_hash(rec[b[0]:].tobytes()))
                ndocs += 1
        carry = buf[prev:].copy()
        pos = end
        if pos % (2_000_000_000) < CHUNK:
            print(f"  {pos:,}/{N:,} tok, {ndocs:,} docs, {len(hashes):,} unique ({time.time()-t0:.0f}s)",
                  flush=True)

    out = np.fromiter(hashes, dtype=np.uint64, count=len(hashes))
    np.save(args.out, out)
    dups = ndocs - len(out)
    print(f"wrote {args.out}: {len(out):,} unique doc hashes from {ndocs:,} docs, {N:,} tokens, "
          f"{dups:,} duplicate docs ({time.time()-t0:.0f}s)", flush=True)
    if args.assert_unique and dups > 0:
        print(f"FAIL: corpus has {dups:,} duplicate documents (expected 0 for a disjoint concat)", flush=True)
        raise SystemExit(1)
    if args.assert_unique:
        print("PASS: zero duplicate documents -- corpus is fully disjoint", flush=True)


if __name__ == "__main__":
    main()
