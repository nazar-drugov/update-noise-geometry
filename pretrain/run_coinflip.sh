#!/usr/bin/env bash
# Coin-flip Muon/AdamW at 1.2B, paper conditions (see COINFLIP_PLAN.md).
#
#   ./run_coinflip.sh                 # all three variants
#   ./run_coinflip.sh p0.5            # one variant
#   RESUME=1 ./run_coinflip.sh        # exact continuation (coin RNG + counters resume too)
#   MICRO=1 ./run_coinflip.sh         # fallback if micro_batch=2 OOMs (coinflip is the tightest config)
#
# All three share ONE lr (2e-3) and ONE wd (0.2) across both arms -- Moonlight RMS-matching puts the
# Muon update at AdamW's scale. Warmup 2000 (AdamW's), since that is the LR scale we anchor to.
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python and torchrun; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/torchrun" ] || { echo "no torchrun in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
DATA=$MUON_DATA
TRAIN=$DATA/mix_tokens_24b/tokens_train.bin
VAL=$DATA/c4_tokens_24b/tokens_val.bin
LOGBASE=$DATA/runs_1p2b
# RUNDIR = the checkout this script lives in, so the job runs THIS train.py/optimizers.py. Override
# with RUNDIR=... if needed. (Avoids silently running a different checkout's code.)
RUNDIR=${RUNDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
STEPS=23042
MICRO=${MICRO:-2}
mkdir -p "$LOGBASE" "$DATA/logs" "$DATA/tmp"

ARMS=("$@"); [ $# -eq 0 ] && ARMS=(p0.5 anneal p0.9)

for V in "${ARMS[@]}"; do
  case "$V" in
    p0.1)   OPT=coinflip;        EXTRA="--muon-prob 0.1" ;;
    p0.25)  OPT=coinflip;        EXTRA="--muon-prob 0.25" ;;
    p0.5)   OPT=coinflip;        EXTRA="--muon-prob 0.5" ;;
    p0.75)  OPT=coinflip;        EXTRA="--muon-prob 0.75" ;;
    p0.9)   OPT=coinflip;        EXTRA="--muon-prob 0.9" ;;
    anneal) OPT=coinflip_anneal; EXTRA="" ;;             # p: 1.0 -> 0.0 linearly over STEPS
    *) echo "unknown variant $V (want: p0.1 | p0.25 | p0.5 | p0.75 | p0.9 | anneal)"; exit 1 ;;
  esac
  TAG=coinflip_${V}
  RESUME_ARG=""; [ "${RESUME:-0}" = "1" ] && RESUME_ARG="--resume auto"

  bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J cf_${V}
#BSUB -W 48:00
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=512GB]"
#BSUB -gpu "num=8:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3"
#BSUB -o $DATA/logs/${TAG}_%J.out
#BSUB -e $DATA/logs/${TAG}_%J.err
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=$DATA/tmp/ind_${TAG}_\${LSB_JOBID}
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
cd $RUNDIR
echo "host \$(hostname) ${TAG} 1.2B 1x-Chinchilla steps=$STEPS micro=$MICRO \$(date)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ' -   # dirty-node check
"$BIN/torchrun" --standalone --nproc_per_node=8 train.py \\
  --optimizer ${OPT} ${EXTRA} ${RESUME_ARG} \\
  --arch llama_1p2b \\
  --data memmap --train-bin $TRAIN --val-bin $VAL \\
  --total-steps $STEPS --global-batch 256 --micro-batch $MICRO --seq-len 4096 \\
  --eval-every 0 --full-eval-every 1000 \\
  --ckpt-every 1000 --keep-ckpts ${KEEP:-0} \\
  --log-dir $LOGBASE/${TAG}
EOF
done
bjobs 2>/dev/null | grep -E "JOBID|cf_" || true
