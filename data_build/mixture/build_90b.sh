#!/usr/bin/env bash
# Build the ~90B-unique mixture bin (mix_tokens_90b) for 520M @ 8x Chinchilla (85.91B needed).
# Same pipeline/weights as mix_24b_build, larger target. tokenize -> assemble -> verify in one job.
set -uo pipefail
# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/python" ] || { echo "no python in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
D=$MUON_DATA
SCR=$D/mix_24b_build            # tokenize_mixture / assemble_mixture / verify_mixture live here
RAW=$D/mix_90b_build/raw
OUT=$D/mix_tokens_90b
TOTAL=90000000000
mkdir -p "$RAW" "$OUT" "$D/logs"
bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J mix_90b
#BSUB -W 12:00
#BSUB -n 32
#BSUB -R "span[hosts=1] rusage[mem=192GB]"
#BSUB -o $D/logs/mix_90b_%J.out
#BSUB -e $D/logs/mix_90b_%J.err
set +u; source \$HOME/.bashrc >/dev/null 2>&1 || true; set -uo pipefail
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
echo "host \$(hostname) START \$(date) ulimit -f=\$(ulimit -f) HF_TOKEN=\${HF_TOKEN:+present}"
cd $SCR
echo "===== STAGE 1: tokenize ~99B raw (90B x 1.1 margin) ====="
$BIN/python -u tokenize_mixture.py --out-dir "$RAW" --total-tokens $TOTAL --margin 1.1 \\
  --sources dclm,starcoder,proofpile --seed 888 --poll 60 --stall 900 || { echo STAGE1_FAIL; exit 1; }
echo "===== STAGE 2: assemble -> 90B unique ====="
$BIN/python -u assemble_mixture.py --raw-dir "$RAW" --out-dir "$OUT" --total-tokens $TOTAL || { echo STAGE2_FAIL; exit 1; }
echo "===== VERIFY ====="
$BIN/python -u verify_mixture.py --out-dir "$OUT" --total-tokens $TOTAL
echo "ALL DONE \$(date)"
EOF
