#!/usr/bin/env bash
# Submit the full deduped 24.5B C4-EN rebuild as ONE bsub job (batch nodes have unlimited fsize
# + internet). Stage 1 tokenize (robust, restartable) -> Stage 2 dedup -> verify. Idempotent:
# Stage 1 workers resume from their shard frontiers, so a requeued job continues where it left off.
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/python" ] || { echo "no python in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
D=$MUON_DATA
BUILD=$D/c4_24b_build
RAW=$BUILD/raw
OLD=$D/c4_tokens_14b
OUT=$D/c4_tokens_24b
LOGS=$D/logs
mkdir -p "$RAW" "$LOGS"

RAW_TRAIN=15000000000
RAW_VAL=100000000
FINAL_TRAIN=24500000000
FINAL_VAL=50000000

bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J c4_24b_build
#BSUB -W 8:00
#BSUB -n 32
#BSUB -R "span[hosts=1] rusage[mem=96GB]"
#BSUB -o $LOGS/c4_24b_%J.out
#BSUB -e $LOGS/c4_24b_%J.err
set -uo pipefail
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=2
export OMP_NUM_THREADS=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
echo "host \$(hostname) START \$(date)  ulimit -f=\$(ulimit -f)"
cd $BUILD

echo "===== STAGE 1: tokenize fresh C4 (robust) ====="
$BIN/python -u tokenize_new_c4.py --out-dir "$RAW" \\
  --train-tokens $RAW_TRAIN --val-tokens $RAW_VAL \\
  --workers 16 --val-workers 8 --seed 777 --poll 60 --stall 600 || { echo "STAGE1 FAILED"; exit 1; }

echo "===== STAGE 2: dedup build ====="
$BIN/python -u dedup_build.py --old-dir "$OLD" --manifest "$RAW/manifest.json" \\
  --out-dir "$OUT" --train-tokens $FINAL_TRAIN --val-tokens $FINAL_VAL || { echo "STAGE2 FAILED"; exit 1; }

echo "===== VERIFY ====="
$BIN/python -u verify_dataset.py --out-dir "$OUT" \\
  --train-tokens $FINAL_TRAIN --val-tokens $FINAL_VAL
echo "ALL DONE \$(date)"
EOF
echo "--- submitted; my jobs ---"
bjobs 2>/dev/null | grep -E "c4_24b|JOBID"
