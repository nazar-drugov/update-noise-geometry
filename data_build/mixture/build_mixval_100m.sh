#!/usr/bin/env bash
# Build mix_heldout_val100m: a ~100M-token in-distribution mixture validation set (DCLM/StarCoder/ProofPile-2,
# same ratios), PROVABLY DISJOINT from BOTH the 24B PT-train (mix_tokens_24b) AND the 1.5B CPT-train
# (mix_heldout_1p5b). This is the held-out mixture-val for scoring the CPT experiment's checkpoints
# in-distribution (CONTINUED_PT_GRID_PLAN.md / CPT_RESULTS.md) — unlike C4-EN, which is out-of-distribution.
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
H24=$D/mix_24b_dochashes.npy                    # 24B PT-train doc hashes
HCPT=$D/mix_heldout_1p5b/dochashes.npy          # 1.5B CPT-train doc hashes
HBOTH=$D/mix_ptcpt_dochashes.npy                # union exclusion set (built below)
OUT=$D/mix_heldout_val100m
TOTAL=100000000                                 # 100M val tokens
SEED=20260817
LOGS=$D/logs
mkdir -p "$LOGS"
bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J mixval_100m
#BSUB -W 4:00
#BSUB -n 8
#BSUB -R "span[hosts=1] rusage[mem=96GB]"
#BSUB -o $LOGS/mixval_100m_%J.out
#BSUB -e $LOGS/mixval_100m_%J.err
set +u; source \$HOME/.bashrc >/dev/null 2>&1 || true; set -uo pipefail
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd $BUILD
echo "host \$(hostname) START \$(date)"
# 1) union of the two exclusion sets (PT-train + CPT-train)
if [ ! -f "$HBOTH" ]; then
  echo "== [1/4] building union exclusion set (24B + 1.5B-CPT) =="
  $BIN/python -u -c "import numpy as np; a=np.load('$H24'); b=np.load('$HCPT'); u=np.unique(np.concatenate([a,b])); np.save('$HBOTH', u); print('union hashes:', len(u))"
fi
# 2) assemble a 100M slice disjoint from BOTH
if [ ! -f "$OUT/tokens_train.bin" ]; then
  echo "== [2/4] assembling 100M disjoint mixture-val =="
  $BIN/python -u assemble_mixture.py --raw-dir $RAW --out-dir $OUT --total-tokens $TOTAL --exclude-hashes $HBOTH --seed $SEED
fi
echo "== [3/4] verify_mixture =="
$BIN/python -u verify_mixture.py --out-dir $OUT --total-tokens $TOTAL
echo "== [4/4] disjointness vs (24B ∪ CPT-train) =="
$BIN/python -u hash_bin_docs.py --bin $OUT/tokens_train.bin --out $OUT/dochashes.npy --assert-unique
$BIN/python -u - <<'PY'
import numpy as np
a=set(np.load("$HBOTH").tolist()); b=np.load("$OUT/dochashes.npy")
inter=sum(1 for x in b.tolist() if x in a)
print(f"val docs={len(b):,}  shared-with-(PT∪CPT)={inter}")
raise SystemExit(0 if inter==0 else 1)
PY
echo "DONE \$(date)"
EOF
echo "--- submitted ---"; bjobs 2>/dev/null | grep -E "JOBID|mixval" || true
