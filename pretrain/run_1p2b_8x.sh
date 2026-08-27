#!/usr/bin/env bash
# Llama-1.2B at 8x Chinchilla (AdamW vs Muon) with an nx-Chinchilla checkpoint ladder.
# See TRAINING_PLAN_1P2B_8X.md.
#
#   ./run_1p2b_8x.sh                       # both arms
#   ./run_1p2b_8x.sh muon                  # one arm
#   RESUME=1 ./run_1p2b_8x.sh adam         # exact continuation (8x needs ~5 wall windows)
#   RESUME=1 DEPEND=<jobid> ./run_1p2b_8x.sh adam   # queue a continuation behind a running job
#
# Budget: 184,336 steps x (256*4096) = 193.29B tokens = 8.00x Chinchilla (1.2B non-embed 1,208,059,392).
# Checkpoints: full state every 4,000 steps AND at each nx-Chinchilla mark (n*23,042), kept forever
# (--keep-ckpts 0). Paper HPs (Tables 163/175 row-0): AdamW lr 2e-3 (default) wd 0.2 (default) clip 1
# warmup 1000; Muon matrix lr 4e-3 (NOT the 1x run's 8e-3) wd 0.1/clip 2/warmup 0/scalar 1.2e-3/eps
# 1e-15 all defaults. Data: mix_tokens_193b (90B corpus + disjoint 103B delta; see build_193b.sh).
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python and torchrun; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/torchrun" ] || { echo "no torchrun in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
DATA=$MUON_DATA
TRAIN=$DATA/mix_tokens_193b/tokens_train.bin
VAL=$DATA/c4_tokens_24b/tokens_val.bin
LOGBASE=$DATA/runs_1p2b_8x
RUNDIR=${RUNDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # this checkout (has --muon-scale etc.), not main
STEPS=184336
NX="23042,46084,69126,92168,115210,138252,161294"   # 1x..7x marks (8x is the final ckpt)
MICRO=${MICRO:-2}    # 1.2B on H100-80GB: micro 2 peaks ~65GiB; micro 4 OOMs (matches run_1p2b.sh)
mkdir -p "$LOGBASE" "$DATA/logs" "$DATA/tmp"

ARMS=("$@"); [ $# -eq 0 ] && ARMS=(adam muon)

for ARM in "${ARMS[@]}"; do
  case "$ARM" in
    adam) OPT=adam; HP="--warmup 1000 --grad-clip 1" ;;   # lr 2e-3, wd 0.2 = defaults; Table 163
    muon) OPT=muon; HP="--lr 4e-3" ;;                     # wd 0.1/clip 2/warmup 0/scalar 1.2e-3/eps 1e-15 = defaults; Table 175
    # Coin-flip Muon/AdamW (COINFLIP_PLAN.md): Moonlight RMS-matching puts the Muon update at AdamW's
    # scale, so BOTH arms share ONE lr (2e-3 = COINFLIP_HP default, i.e. AdamW's) and ONE wd (0.2).
    # We therefore also anchor to AdamW's 8x schedule knobs: warmup 1000, clip 1 (Table 163).
    cf_p0.5) OPT=coinflip; HP="--muon-prob 0.5 --warmup 1000 --grad-clip 1" ;;
    cf_p0.1) OPT=coinflip; HP="--muon-prob 0.1 --warmup 1000 --grad-clip 1" ;;
    # Pure Muon-RMS (Moonlight 0.2*sqrt(max) scaling). RMS-matching puts the update at AdamW's scale, so we
    # take AdamW's LR value: lr 2e-3 (= AdamW's = the 1x muon_rms optimum). Otherwise the exact 1x muon_rms
    # recipe scaled to 8x -- Muon defaults warmup 0 / clip 2 / wd 0.1 / scalar 1.2e-3 (only lr + rms set).
    muon_rms) OPT=muon; HP="--lr 2e-3 --muon-scale rms" ;;
    *) echo "unknown arm $ARM (want: adam | muon | muon_rms | cf_p0.5 | cf_p0.1)"; exit 1 ;;
  esac
  RESUME_ARG=""; [ "${RESUME:-0}" = "1" ] && RESUME_ARG="--resume auto"
  DEPEND_LINE=""; [ -n "${DEPEND:-}" ] && DEPEND_LINE="#BSUB -w \"ended(${DEPEND})\""

  bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J f1p2b8x_${ARM}
#BSUB -W 48:00
$DEPEND_LINE
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=512GB]"
#BSUB -gpu "num=8:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3"
#BSUB -o $DATA/logs/f1p2b8x_${ARM}_%J.out
#BSUB -e $DATA/logs/f1p2b8x_${ARM}_%J.err
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=$DATA/tmp/ind_f1p2b8x_${ARM}_\${LSB_JOBID}
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
cd $RUNDIR
echo "host \$(hostname) ${ARM} 1.2B 8x-Chinchilla steps=$STEPS micro=$MICRO \$(date)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ' -   # dirty-node check
"$BIN/torchrun" --standalone --nproc_per_node=8 train.py \\
  --optimizer ${OPT} ${HP} ${RESUME_ARG} \\
  --arch llama_1p2b \\
  --data memmap --train-bin $TRAIN --val-bin $VAL \\
  --total-steps $STEPS --global-batch 256 --micro-batch $MICRO --seq-len 4096 \\
  --eval-every 0 --full-eval-every 4000 \\
  --ckpt-every 4000 --keep-ckpts 0 --ckpt-at "$NX" \\
  --log-dir $LOGBASE/${ARM}
EOF
done
bjobs 2>/dev/null | grep -E "JOBID|f1p2b8x" || true
