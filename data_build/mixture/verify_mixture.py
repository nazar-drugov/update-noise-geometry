"""Verify the assembled mixture training bin: exact token count, zero duplicate documents,
clean bos..eos framing, and realized source proportions matching the paper's weights."""
from __future__ import annotations

import argparse
import json
import os
import numpy as np

EOS, BOS = 128001, 128000
CHUNK = 200_000_000


def expected_pct():
    """Canonical weights, straight from the tokenizer's SOURCES table (single source of truth)."""
    from tokenize_mixture import SOURCES
    w = {k: v[0] for k, v in SOURCES.items()}
    s = sum(w.values())
    return {k: 100 * v / s for k, v in w.items()}


def iter_docs(path):
    arr = np.memmap(path, dtype=np.uint32, mode="r")
    N = len(arr)
    carry = np.empty(0, dtype=np.uint32)
    pos = 0
    while pos < N:
        end = min(pos + CHUNK, N)
        buf = np.asarray(arr[pos:end], dtype=np.uint32)
        if carry.size:
            buf = np.concatenate((carry, buf))
        eos_idx = np.flatnonzero(buf == EOS)
        prev = 0
        for e in eos_idx:
            yield buf[prev:e + 1]
            prev = e + 1
        carry = buf[prev:].copy()
        pos = end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--total-tokens", type=int, default=24_161_187_840)
    a = ap.parse_args()

    path = os.path.join(a.out_dir, "tokens_train.bin")
    ntok = os.path.getsize(path) // 4
    print(f"  tokens: {ntok:,} (target {a.total_tokens:,})", flush=True)

    seen = set()
    dups = bad = ndocs = 0
    for d in iter_docs(path):
        ndocs += 1
        if d[0] != BOS or d[-1] != EOS:
            bad += 1
        h = hash(d.tobytes())
        if h in seen:
            dups += 1
        else:
            seen.add(h)
    print(f"  docs: {ndocs:,} | dup_docs: {dups} | non-delimited: {bad}", flush=True)

    stats = json.load(open(os.path.join(a.out_dir, "mixture_stats.json")))
    tot = stats["total"]
    EXPECT = expected_pct()
    print("  realized mixture:")
    ok_mix = True
    for k, v in stats["by_source"].items():
        pct = 100 * v / tot
        exp = EXPECT.get(k, 0.0)
        good = abs(pct - exp) < 0.05
        ok_mix &= good
        print(f"    {k:22s} {pct:6.2f}%  (expect {exp:5.2f}%)  {'ok' if good else 'MISMATCH'}", flush=True)

    checks = [
        (ntok == a.total_tokens, f"exact token count {a.total_tokens:,}"),
        (dups == 0, "zero duplicate documents"),
        (bad == 0, "all docs bos..eos delimited"),
        (ok_mix, "mixture weights match the paper (within 0.05%)"),
    ]
    for ok, name in checks:
        print(f"  {'PASS' if ok else 'FAIL'} {name}", flush=True)
    print("VERIFY: " + ("ALL PASS" if all(o for o, _ in checks) else "FAILURES PRESENT"), flush=True)
    raise SystemExit(0 if all(o for o, _ in checks) else 1)


if __name__ == "__main__":
    main()
