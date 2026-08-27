#!/usr/bin/env bash
# Submit the paper's pretraining-mixture tokenization (DCLM + StarCoder + ProofPile-2) as one bsub
# job. Batch nodes have unlimited fsize + internet. Idempotent: workers resume from shard frontiers.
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
RAW=$BUILD/raw
LOGS=$D/logs
mkdir -p "$RAW" "$LOGS"

TOTAL=24161187840   # 20 x 1,208,059,392 non-embedding params
MARGIN=1.05         # slack for doc-boundary trim + dedup at assembly

bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J mix_24b
#BSUB -W 8:00
#BSUB -n 32
#BSUB -R "span[hosts=1] rusage[mem=96GB]"
#BSUB -o $LOGS/mix_24b_%J.out
#BSUB -e $LOGS/mix_24b_%J.err
# NOTE: source .bashrc with -u OFF. Under 'set -u' an unbound var inside .bashrc exits the
# shell outright (|| true cannot catch it) and the job dies silently at t=1s.
set +u
source \$HOME/.bashrc >/dev/null 2>&1 || true    # exports HF_TOKEN (gated bigcode/starcoderdata)
set -uo pipefail
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=2
export OMP_NUM_THREADS=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
echo "host \$(hostname) START \$(date) ulimit -f=\$(ulimit -f) HF_TOKEN=\${HF_TOKEN:+present}"
cd $BUILD
$BIN/python -u tokenize_mixture.py --out-dir "$RAW" \\
  --total-tokens $TOTAL --margin $MARGIN \\
  --sources dclm,starcoder,proofpile --seed 777 --poll 60 --stall 900
echo "TOKENIZE DONE \$(date)"
EOF
echo "--- submitted ---"
bjobs 2>/dev/null | grep -E "JOBID|mix_24b"
