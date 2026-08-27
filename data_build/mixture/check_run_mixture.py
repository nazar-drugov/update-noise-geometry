"""Does a given run actually see the paper's data mixture?

A run that stops before consuming the whole corpus (e.g. the 520M at 10.74B of 24.16B tokens) reads a
SUBSET of the bin. `ResumableMemmapData` permutes all blocks and shards them across ranks, so that
subset is a uniformly random sample rather than a prefix -- which should preserve the mixture. This
script does not take that on faith: it reconstructs the exact set of blocks the run consumes and sums
the true per-source token counts over precisely those blocks, using the source index built by
`mix_24b_build/build_source_index.py`.

    python check_run_mixture.py --steps 10241 --global-batch 256          # 520M AdamW
    python check_run_mixture.py --steps 20483 --global-batch 128          # 520M Muon
    python check_run_mixture.py --steps 23042 --global-batch 256          # the completed 1.2B runs
"""
from __future__ import annotations

import argparse
import os

import numpy as np

INDEX = os.path.join(os.environ.get("MUON_DATA", "."), "mix_tokens_24b/mixture_index.npz")
# the paper's weights (marin experiments/datasets/dclm.py), incl. ProofPile-2's internal split
PAPER = {"dclm_baseline": 92.57, "starcoderdata": 6.09,
         "pp2_arxiv": 0.71, "pp2_openwebmath": 0.37, "pp2_algebraicstack": 0.27}


def consumed_blocks(n_blocks, steps, global_batch, world, micro_batch, seed):
    """Exactly the blocks ResumableMemmapData serves over `steps` steps -- same permutation, same
    rank sharding, same per-rank batching, same epoch-tail drop."""
    per_step_per_rank = global_batch // world           # sequences each rank pulls per step
    assert per_step_per_rank % micro_batch == 0
    batches_per_step = per_step_per_rank // micro_batch
    out = []
    for rank in range(world):
        order = np.random.default_rng(seed).permutation(n_blocks)[rank::world]
        per_rank = len(order)
        bpe = per_rank // micro_batch                   # epoch tail dropped, as in data.py
        need = steps * batches_per_step                 # micro-batches this rank yields
        for j in range(need):
            e, off = divmod(j, bpe)                     # epoch, offset within epoch
            if e > 0:                                   # would wrap the epoch -> reshuffle
                order = np.random.default_rng(seed + e).permutation(n_blocks)[rank::world]
            out.append(order[off * micro_batch:(off + 1) * micro_batch])
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--global-batch", type=int, default=256)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.05, help="max |realized - paper| in percentage pts")
    args = ap.parse_args()

    z = np.load(args.index, allow_pickle=True)
    comp, sources = z["block_comp"], [str(s) for s in z["sources"]]
    n_blocks = comp.shape[0]

    blocks = consumed_blocks(n_blocks, args.steps, args.global_batch, args.world,
                             args.micro_batch, args.seed)
    uniq = np.unique(blocks)
    tot = comp[uniq].sum(axis=0, dtype=np.int64)
    pct = 100.0 * tot / tot.sum()

    print(f"run: {args.steps:,} steps x {args.global_batch} seq x 4096 = "
          f"{args.steps*args.global_batch*4096:,} tokens")
    print(f"blocks consumed: {len(blocks):,} ({len(uniq):,} distinct of {n_blocks:,} "
          f"= {100*len(uniq)/n_blocks:.1f}% of the corpus)")
    print(f"repeats: {len(blocks)-len(uniq):,} (0 => the run never revisits a block)\n")
    print(f"  {'source':22s} {'tokens':>15s}  realized   paper    delta")
    worst = 0.0
    for i, s in enumerate(sources):
        d = pct[i] - PAPER[s]
        worst = max(worst, abs(d))
        print(f"  {s:22s} {tot[i]:>15,}  {pct[i]:6.2f}%  {PAPER[s]:6.2f}%  {d:+6.3f}")
    print(f"\n  worst deviation: {worst:.3f} pp (tolerance {args.tol})")
    ok = worst <= args.tol
    print("MIXTURE: " + ("OK -- this run sees the paper's mixture" if ok else "OUT OF TOLERANCE"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
