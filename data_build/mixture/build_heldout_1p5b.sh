#!/usr/bin/env bash
# Build mix_heldout_1p5b: a ~1.5B-token slice of the paper mixture (DCLM 92.57 / StarCoder 6.09 /
# ProofPile-2 1.34) PROVABLY DISJOINT from mix_tokens_24b (the corpus the 1.2B @ step23042 bases trained
# on). This is the unseen continued-pretraining data for the CPT grid (fantastic/CONTINUED_PT_GRID_PLAN.md).
# 1.5B = a single clean pass for 2794 steps x 128 x 4096 = 1.465B tokens (no repeats, unlike the 1B slice).
#
# Same pipeline/method as build_heldout.sh (the 1B build): hash the 24B bin -> exclusion set, assemble a
# fresh slice from the 90B raw pool with --exclude-hashes, verify, then prove disjointness vs 24B. The 24B
# exclusion hashes already exist, so step 1 is skipped. Fresh SEED so the draw is independent of the 1B slice
# (overlap with the old held-out is irrelevant -- disjointness that matters is vs the 24B TRAIN set).
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/python" ] || { echo "no python in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
D=$MUON_DATA
BUILD=$D/mix_24b_build
RAW=$D/mix_90b_build/raw
HASHES=$D/mix_24b_dochashes.npy   # exclusion set: every doc in the 24B training bin (already built)
OUT=$D/mix_heldout_1p5b
TOTAL=1500000000                  # 1.5B tokens; CPT needs 2794*128*4096 = 1.465B -> single pass, ~35M spare
SEED=20260810                     # distinct from the 1B build's 20260717 and the 24B build's 1234
LOGS=$D/logs
mkdir -p "$LOGS"

bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J heldout_1p5b
#BSUB -W 8:00
#BSUB -n 8
#BSUB -R "span[hosts=1] rusage[mem=96GB]"
#BSUB -o $LOGS/heldout_1p5b_%J.out
#BSUB -e $LOGS/heldout_1p5b_%J.err
set +u; source \$HOME/.bashrc >/dev/null 2>&1 || true; set -uo pipefail
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd $BUILD
echo "host \$(hostname) START \$(date) ulimit -f=\$(ulimit -f)"

if [ ! -f "$HASHES" ]; then
  echo "== [1/4] hashing 24B training bin =="
  $BIN/python -u hash_bin_docs.py --bin $D/mix_tokens_24b/tokens_train.bin --out $HASHES
else
  echo "== [1/4] exclusion hashes already exist: $HASHES =="
fi

if [ ! -f "$OUT/tokens_train.bin" ]; then
  echo "== [2/4] assembling 1.5B disjoint slice =="
  $BIN/python -u assemble_mixture.py --raw-dir $RAW --out-dir $OUT \
    --total-tokens $TOTAL --exclude-hashes $HASHES --seed $SEED
else
  echo "== [2/4] slice already assembled: $OUT/tokens_train.bin =="
fi

echo "== [3/4] verify_mixture =="
$BIN/python -u verify_mixture.py --out-dir $OUT --total-tokens $TOTAL

echo "== [4/4] disjointness check vs 24B =="
$BIN/python -u hash_bin_docs.py --bin $OUT/tokens_train.bin --out $OUT/dochashes.npy --assert-unique
$BIN/python -u - <<'PY'
import numpy as np
a = set(np.load("$HASHES").tolist())
b = np.load("$OUT/dochashes.npy")
inter = sum(1 for x in b.tolist() if x in a)
print(f"slice docs={len(b):,}  shared-with-24B={inter}")
raise SystemExit(0 if inter == 0 else 1)
PY

echo "DONE \$(date)"
EOF
echo "--- submitted ---"
bjobs 2>/dev/null | grep -E "JOBID|heldout_1p5b" || true
