#!/usr/bin/env bash
# Submit the paper-conditions Llama-1.2B 1x-Chinchilla arms (AdamW vs Muon) on 8xH100.
#
#   ./run_1p2b.sh                     # both paper arms (adam, muon)
#   ./run_1p2b.sh muon                # one arm
#   ./run_1p2b.sh "muon_rms 1e-3"     # Muon w/ Moonlight (0.2*sqrt(max)) scaling at a given matrix LR
#   RESUME=1 ./run_1p2b.sh muon       # resume whatever is in each log dir (exact continuation)
#
# Arms are single tokens {adam, muon} OR "muon_rms <lr>" (LR required; the Moonlight-scaled update is
# ~0.2*sqrt(d)=7.84x bigger than aspect Muon on square/gate-up, 15.7x on down-proj, so it needs a much
# lower LR AND rebalances toward down-proj -- see optimizers.py Muon docstring). Anchors at 1.2B-1x:
# std-Muon matrix LR is 8e-3 (aspect), so the effective-step-matched rms LR is 8e-3/7.84 ~= 1e-3; the
# coin-flip/Moonlight anchor (shared with AdamW) is 2e-3. Sweep {5e-4, 1e-3, 2e-3}. WD stays Muon's 0.1.
#
# Warmup is intentionally NOT passed: train.py applies the paper's per-optimizer default (2000 for AdamW,
# 0 for Muon incl. muon_rms -- still Muon, no cold-v problem -- Tables 160 / 172).
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python and torchrun; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/torchrun" ] || { echo "no torchrun in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
DATA=$MUON_DATA
TRAIN=$DATA/mix_tokens_24b/tokens_train.bin      # DCLM+StarCoder+ProofPile, the paper's mixture
VAL=$DATA/c4_tokens_24b/tokens_val.bin           # C4-EN, the paper's (out-of-domain) metric
LOGBASE=$DATA/runs_1p2b
# RUNDIR = this checkout (so the job runs THIS train.py/optimizers.py, incl. --muon-scale). Critical:
# a hardcoded main path would run code lacking the flag. Override with RUNDIR=... if needed.
RUNDIR=${RUNDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
STEPS=23042                                       # 20 x 1,208,059,392 non-embed / (256*4096)
MICRO=${MICRO:-2}
mkdir -p "$LOGBASE" "$DATA/logs" "$DATA/tmp"

ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=(adam muon)

for SPEC in "${ARMS[@]}"; do
  set -- $SPEC; OPT=$1; ARMLR=${2:-}
  SCALE_ARG=""; TAG=$OPT
  case "$OPT" in
    adam) OPTNAME=adam; LR_ARG="" ;;              # ADAMW_HP default 2e-3
    muon) OPTNAME=muon; LR_ARG="--lr 8e-3" ;;     # paper's 1x optimum (2.886 vs 2.891 @ 4e-3)
    muon_rms)                                     # Muon + Moonlight rms scaling; LR required
      [ -n "$ARMLR" ] || { echo "muon_rms needs an LR, e.g. 'muon_rms 1e-3'"; exit 1; }
      OPTNAME=muon; LR_ARG="--lr $ARMLR"; SCALE_ARG="--muon-scale rms"; TAG=muon_rms_${ARMLR} ;;
    *) echo "unknown arm $OPT"; exit 1 ;;
  esac
  RESUME_ARG=""; [ "${RESUME:-0}" = "1" ] && RESUME_ARG="--resume auto"

  bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J f1p2b_${TAG}
#BSUB -W 48:00
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=512GB]"
#BSUB -gpu "num=8:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3"
#BSUB -o $DATA/logs/f1p2b_${TAG}_%J.out
#BSUB -e $DATA/logs/f1p2b_${TAG}_%J.err
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=$DATA/tmp/ind_f1p2b_${TAG}_\${LSB_JOBID}
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
cd $RUNDIR
echo "host \$(hostname) ${TAG} 1.2B 1x-Chinchilla steps=$STEPS micro=$MICRO \$(date)"
"$BIN/torchrun" --standalone --nproc_per_node=8 train.py \\
  --optimizer ${OPTNAME} ${LR_ARG} ${SCALE_ARG} ${RESUME_ARG} \\
  --arch llama_1p2b \\
  --data memmap --train-bin $TRAIN --val-bin $VAL \\
  --total-steps $STEPS --global-batch 256 --micro-batch $MICRO --seq-len 4096 \\
  --eval-every 0 --full-eval-every 1000 \\
  --ckpt-every 1000 --keep-ckpts ${KEEP:-3} \\
  --log-dir $LOGBASE/${TAG}
EOF
done
bjobs 2>/dev/null | grep -E "JOBID|f1p2b" || true
