#!/usr/bin/env bash
# Build mix_heldout_1b: a ~1B-token slice of the paper mixture (DCLM 92.57 / StarCoder 6.09 /
# ProofPile-2 1.34) that is PROVABLY DISJOINT from mix_tokens_24b -- the corpus the 1.2B adam/muon
# @ step23042 models trained on. This is the "unseen training data" for the optimizer update-geometry
# probe (an experiment outside this release).
#
# Method: hash every document in the 24B training bin, then assemble a fresh 1B slice from the
# (complete, much larger) 90B raw pool with --exclude-hashes, so any 24B document drawn again is
# skipped. Disjointness is then re-verified by intersecting the slice's doc hashes with the 24B set.
#
# Reuses this dir's pipeline (assemble_mixture.py / hash_bin_docs.py / verify_mixture.py). Draws from
# mix_90b_build/raw (finished); does NOT touch mix_193b_build/raw (a tokenize job is still writing it).
# Idempotent: skips the hash / assemble steps if their outputs already exist.
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/python" ] || { echo "no python in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
D=$MUON_DATA
BUILD=$D/mix_24b_build            # assemble_mixture.py + hash_bin_docs.py + tokenize_mixture.SOURCES
RAW=$D/mix_90b_build/raw         # complete raw pool to draw disjoint docs from
HASHES=$D/mix_24b_dochashes.npy  # exclusion set: every doc in the 24B training bin
OUT=$D/mix_heldout_1b
TOTAL=1000000000                 # 1.0B tokens; probe needs 100*256*4096 = 104.9M, ~10x headroom
SEED=20260717                    # assemble draw seed (distinct from the 24B build's 1234)
LOGS=$D/logs
mkdir -p "$LOGS"

bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J heldout_1b
#BSUB -W 8:00
#BSUB -n 8
#BSUB -R "span[hosts=1] rusage[mem=96GB]"
#BSUB -o $LOGS/heldout_1b_%J.out
#BSUB -e $LOGS/heldout_1b_%J.err
set +u; source \$HOME/.bashrc >/dev/null 2>&1 || true; set -uo pipefail
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd $BUILD
echo "host \$(hostname) START \$(date) ulimit -f=\$(ulimit -f)"

# 1) hash the 24B training bin's documents -> the exclusion set (blake2b, process-stable)
if [ ! -f "$HASHES" ]; then
  echo "== [1/4] hashing 24B training bin =="
  $BIN/python -u hash_bin_docs.py --bin $D/mix_tokens_24b/tokens_train.bin --out $HASHES
else
  echo "== [1/4] exclusion hashes already exist: $HASHES =="
fi

# 2) assemble a ~1B disjoint slice from the 90B raw pool
if [ ! -f "$OUT/tokens_train.bin" ]; then
  echo "== [2/4] assembling 1B disjoint slice =="
  $BIN/python -u assemble_mixture.py --raw-dir $RAW --out-dir $OUT \
    --total-tokens $TOTAL --exclude-hashes $HASHES --seed $SEED
else
  echo "== [2/4] slice already assembled: $OUT/tokens_train.bin =="
fi

# 3) verify the slice: exact token count, bos..eos framing, no internal dup docs, mixture ratios
echo "== [3/4] verify_mixture =="
$BIN/python -u verify_mixture.py --out-dir $OUT --total-tokens $TOTAL

# 4) disjointness proof: hash the slice, assert-unique, then intersect with the 24B set == empty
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
bjobs 2>/dev/null | grep -E "JOBID|heldout" || true
