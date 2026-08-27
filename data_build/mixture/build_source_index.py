"""Rebuild an exact token -> source map for mix_tokens_24b, without touching the 97 GB bin.

`assemble_mixture.py` knew each document's source as it wrote it, but recorded only the global
totals (mixture_stats.json). To answer "does a *partial* run see the right mixture?" we need to know
which source every token came from. This replays the assembly deterministically -- same manifest,
same seed, same dedup, same draw order -- but records (source, length) per document instead of
writing tokens.

The replay is faithful because assembly is deterministic:
  * rng = default_rng(1234) drives every source draw;
  * sources and shards are iterated in sorted order;
  * dedup keys on hash(doc.tobytes()). Python randomizes hash() for bytes per process, which changes
    the hash VALUES but not the outcome: identical byte strings always collide within a process, and
    two *distinct* documents colliding on 64 bits is astronomically unlikely. So the set of skipped
    docs is the same in any process.

Faithfulness is not assumed -- it is PROVEN: the replay's per-source token totals must match
mixture_stats.json to the token. If they do, the replay reproduced the identical document sequence,
so the offsets it computes are the real ones.

Emits mixture_index.npz:
    doc_end (int64, n_docs)  cumulative end offset of each doc in the assembled stream
    doc_src (uint8, n_docs)  source id of each doc
    sources (list[str])      id -> name
    block_comp (int32, n_blocks x n_src)  tokens from each source in each 4096-token block

`block_comp` is the reusable artifact: any run's realized mixture is just the sum of block_comp over
the blocks that run consumes.

    python build_source_index.py --raw-dir raw --out-dir $MUON_DATA/mix_tokens_24b
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from assemble_mixture import iter_docs   # reuse the EXACT reader used at assembly time

T = 4096   # seq_len; blocks are cut every T tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--total-tokens", type=int, default=24_161_187_840)
    ap.add_argument("--seed", type=int, default=1234)      # must match assemble_mixture.py
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.raw_dir, "manifest.json")))
    stats = json.load(open(os.path.join(args.out_dir, "mixture_stats.json")))

    # --- identical target computation to assemble_mixture.py ---
    from tokenize_mixture import SOURCES
    w = {k: SOURCES[k][0] for k in man}
    wsum = sum(w.values())
    need = {k: args.total_tokens * w[k] / wsum for k in man}

    iters = {k: iter_docs(sorted(d.items())) for k, d in man.items()}
    got = {k: 0 for k in man}
    seen = set()
    rng = np.random.default_rng(args.seed)
    keys = list(man)
    src_id = {k: i for i, k in enumerate(man)}

    doc_end, doc_src = [], []
    written = 0
    t0 = time.time()
    while written < args.total_tokens and keys:
        rem = np.array([max(0.0, need[k] - got[k]) for k in keys])
        if rem.sum() <= 0:
            break
        k = keys[int(rng.choice(len(keys), p=rem / rem.sum()))]
        try:
            doc = next(iters[k])
        except StopIteration:
            keys.remove(k)
            continue
        h = hash(doc.tobytes())
        if h in seen:
            continue
        seen.add(h)
        room = args.total_tokens - written
        n = min(len(doc), room)
        written += n
        got[k] += n
        doc_end.append(written)
        doc_src.append(src_id[k])
        if written % 4_000_000_000 < 2000:
            print(f"  {written:,}/{args.total_tokens:,} ({time.time()-t0:.0f}s)", flush=True)

    doc_end = np.asarray(doc_end, dtype=np.int64)
    doc_src = np.asarray(doc_src, dtype=np.uint8)
    print(f"replayed {len(doc_end):,} docs, {written:,} tokens in {time.time()-t0:.0f}s", flush=True)

    # --- PROVE the replay is faithful: totals must match the real assembly, to the token ---
    ok = (written == stats["total"])
    print("\nreplay vs mixture_stats.json:")
    for k in man:
        match = got[k] == stats["by_source"][k]
        ok &= match
        print(f"  {k:22s} replay {got[k]:>15,}  actual {stats['by_source'][k]:>15,}  "
              f"{'OK' if match else 'MISMATCH'}")
    print(f"  {'TOTAL':22s} replay {written:>15,}  actual {stats['total']:>15,}")
    if not ok:
        raise SystemExit("REPLAY IS NOT FAITHFUL -- the index would be wrong; aborting")
    print("PASS replay reproduced the assembly exactly -> offsets are the real ones", flush=True)

    # --- per-block source composition (the reusable artifact) ---
    n_blocks = (written - 1) // T
    n_src = len(man)
    doc_start = np.empty_like(doc_end)
    doc_start[0] = 0
    doc_start[1:] = doc_end[:-1]

    b0 = doc_start // T
    b1 = (doc_end - 1) // T
    span = (b1 - b0 + 1).astype(np.int64)          # how many blocks each doc touches
    idx = np.repeat(np.arange(len(doc_end)), span)  # doc index, expanded per touched block
    # block index for each (doc, block) pair
    offs = np.arange(span.sum(), dtype=np.int64) - np.repeat(np.cumsum(span) - span, span)
    blk = np.repeat(b0, span) + offs
    lo = np.maximum(np.repeat(doc_start, span), blk * T)
    hi = np.minimum(np.repeat(doc_end, span), (blk + 1) * T)
    overlap = (hi - lo).astype(np.int32)

    keep = blk < n_blocks                           # drop the ragged tail past the last full block
    comp = np.zeros((n_blocks, n_src), dtype=np.int32)
    np.add.at(comp, (blk[keep], doc_src[idx[keep]]), overlap[keep])
    print(f"block_comp: {comp.shape} ({comp.nbytes/2**20:.0f} MiB), "
          f"{span.sum():,} (doc,block) pairs", flush=True)

    # sanity: per-source totals over all blocks must match (up to the ragged tail)
    tot = comp.sum(axis=0)
    print("\nper-source tokens in full-block region:")
    for k, i in src_id.items():
        print(f"  {k:22s} {tot[i]:>15,}  ({100*tot[i]/tot.sum():.2f}%)")

    out = os.path.join(args.out_dir, "mixture_index.npz")
    np.savez(out, doc_end=doc_end, doc_src=doc_src, block_comp=comp,
             sources=np.array(list(man), dtype=object))
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
