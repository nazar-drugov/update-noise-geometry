"""Assemble the final training stream from per-source raw bins produced by tokenize_mixture.py.

Documents are drawn from the sources with probability proportional to each source's REMAINING token
need, so the realized mixture converges to the paper's weights (DCLM 92.57% / StarCoder 6.09% /
ProofPile-2 1.34%) and the sources stay interleaved throughout training rather than appearing in
blocks. The final document is trimmed so the output lands exactly on --total-tokens.

Documents are deduplicated by content hash. The paper applies no dedup (DCLM-baseline is already
globally deduped), but our robust tokenizer restarts a stalled worker with a fresh shuffle seed,
which can re-emit a document it already wrote -- exactly the bug that put 4.31% duplicate docs in
the old C4 corpus. Deduping here removes that artifact of *our* pipeline, not of the paper's data.

    python assemble_mixture.py --raw-dir raw --out-dir $MUON_DATA/mix_tokens_24b --total-tokens 24161187840
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import numpy as np

EOS = 128001
BOS = 128000
CHUNK = 100_000_000


def stable_hash(b):
    """Process-stable 64-bit content hash. Python's built-in hash(bytes) is randomized per process
    (PYTHONHASHSEED), so it CANNOT be used to dedup against a hash set computed in another process.
    blake2b is stable, so hash_bin_docs.py and this assembler agree on --exclude-hashes."""
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


def iter_docs(paths_with_limits):
    """Yield clean bos..eos documents across a source's shards (each zero-padded past `limit`)."""
    for path, limit in paths_with_limits:
        if not os.path.exists(path):
            continue
        arr = np.memmap(path, dtype=np.uint32, mode="r")
        N = min(limit, len(arr))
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
                rec = buf[prev:e + 1]
                prev = e + 1
                b = np.flatnonzero(rec == BOS)
                if b.size:
                    yield rec[b[0]:]
            carry = buf[prev:].copy()
            pos = end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--total-tokens", type=int, default=24_161_187_840)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--exclude-hashes", default=None,
                    help="path to a .npy uint64 array of doc hashes to SKIP (cross-build dedup, e.g. the "
                         "90B corpus's documents so a concatenated delta is disjoint). When set, both the "
                         "excluded set and the in-loop dedup use blake2b (stable across processes).")
    args = ap.parse_args()

    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)
    man = json.load(open(os.path.join(args.raw_dir, "manifest.json")))

    # Target tokens per source come from the canonical mixture weights (tokenize_mixture.SOURCES),
    # NOT from how much raw we happened to tokenize -- otherwise an over/under-produced shard would
    # silently skew the mixture.
    from tokenize_mixture import SOURCES
    w = {k: SOURCES[k][0] for k in man}
    wsum = sum(w.values())
    need = {k: args.total_tokens * w[k] / wsum for k in man}
    print("targets (from canonical weights):")
    for k, v in need.items():
        have = sum(man[k].values())
        print(f"  {k:22s} {v:>15,.0f} tok ({100*v/args.total_tokens:.2f}%)  raw available {have:,}"
              f"{'  <-- SHORT' if have < v else ''}", flush=True)

    iters = {k: iter_docs(sorted(d.items())) for k, d in man.items()}
    got = {k: 0 for k in man}
    docs = {k: 0 for k in man}
    if args.exclude_hashes:
        ex = np.load(args.exclude_hashes)
        seen = set(int(x) for x in ex)
        hashfn = stable_hash
        print(f"excluding {len(seen):,} doc hashes from {args.exclude_hashes} (blake2b dedup)", flush=True)
    else:
        seen = set()
        hashfn = lambda b: hash(b)          # legacy in-process dedup (unchanged default behavior)
    dups = exhausted = 0     # with --exclude-hashes, `dups` counts both internal + cross-build skips
    rng = np.random.default_rng(args.seed)
    keys = list(man)

    written = 0
    t0 = time.time()
    with open(os.path.join(out, "tokens_train.bin"), "wb") as f:
        while written < args.total_tokens and keys:
            rem = np.array([max(0.0, need[k] - got[k]) for k in keys])
            if rem.sum() <= 0:
                break
            k = keys[int(rng.choice(len(keys), p=rem / rem.sum()))]
            try:
                doc = next(iters[k])
            except StopIteration:
                print(f"  [{k}] source EXHAUSTED at {got[k]:,}/{need[k]:,.0f}", flush=True)
                keys.remove(k)
                exhausted += 1
                continue
            h = hashfn(doc.tobytes())
            if h in seen:
                dups += 1
                continue
            seen.add(h)
            room = args.total_tokens - written
            if len(doc) >= room:
                f.write(np.asarray(doc[:room], dtype=np.uint32).tobytes())
                written += room
                got[k] += room
                docs[k] += 1
                break
            f.write(doc.tobytes())
            written += len(doc)
            got[k] += len(doc)
            docs[k] += 1
            if written % 2_000_000_000 < 100_000:
                print(f"  {written:,}/{args.total_tokens:,} ({time.time()-t0:.0f}s) dups={dups:,}", flush=True)

    print(f"\nwrote {written:,} tokens, {sum(docs.values()):,} docs, {dups:,} dup docs skipped, "
          f"{exhausted} sources exhausted, {time.time()-t0:.0f}s", flush=True)
    print("realized mixture:")
    for k in man:
        print(f"  {k:22s} {got[k]:>15,} tok ({100*got[k]/max(1,written):.2f}%)  {docs[k]:,} docs", flush=True)
    json.dump({"total": written, "by_source": got, "docs": docs, "dups_skipped": dups},
              open(os.path.join(out, "mixture_stats.json"), "w"), indent=1)
    if written < args.total_tokens:
        print("WARNING: short of target -- raise --margin and re-tokenize", flush=True)


if __name__ == "__main__":
    main()
