#!/usr/bin/env bash
# SFT sweep for the Moonlight sec 3.5.1 2x2 optimizer-interchangeability matrix (SFT_PLAN.md).
#
# Run spec: "<pretrain> <sftopt> <lr>"  where pretrain,sftopt in {adam,muon}.
#   no args  -> PHASE 1: the 6 matched-pair LR-sweep runs (pick best lr per SFT optimizer by val loss)
#   args     -> launch exactly those specs (PHASE 2: the 2 unmatched arms at the chosen LRs)
#
# Matched sweep grids (linear decay to 0; Muon ~8x AdamW's LR because our Muon's update RMS is ~8x
# smaller -- see SFT_PLAN.md sec 2):
#   AdamW-SFT: {2e-5, 5e-5, 1e-4}     Muon-SFT: {2e-4, 4e-4, 8e-4}
# Muon-SFT's scalar group (embed/head/norms, on AdamW) is held at 5e-5.
#
#   ./run_sft.sh                                  # phase 1 (6 runs)
#   ./run_sft.sh "adam muon 4e-4" "muon adam 5e-5" # phase 2 (2 unmatched, at chosen LRs)
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python and torchrun; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/torchrun" ] || { echo "no torchrun in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
DATA=$MUON_DATA
SFT=$DATA/${SFTDATA:-tulu_sft_4k}      # SFTDATA=tulu_sft_4k_uniform for the representative-val retrain
# RUNDIR = the checkout this script lives in, so the launched job runs THIS train_sft.py/optimizers.py
# (train_sft.py imports fantastic/* relative to its own __file__). Override with RUNDIR=... if needed.
RUNDIR=${RUNDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PACK_MASK=${PACK_MASK:-0}       # 0 = naive packing (default), 1 = document-masked
# CPT=1 -> continued-pretraining mode (CONTINUED_PT_GRID_PLAN.md): same base ckpts / optimizer tokens /
# schedule as SFT, but data = unseen PT mixture (full-seq LM loss, no masking), 2794 steps, C4-EN val.
CPT=${CPT:-0}
CPT_TRAIN=${CPT_TRAIN:-$DATA/mix_heldout_1p5b/tokens_train.bin}
CPT_VAL=${CPT_VAL:-$DATA/c4_tokens_24b/tokens_val.bin}
CPT_STEPS=${CPT_STEPS:-2794}
STAGE=$([ "$CPT" = "1" ] && echo cpt || echo sft)

# MODEL preset selects the base models to fine-tune (same tulu-3 data + recipe for both):
#   1p2b   (default) the 1.2B @ 1x-Chinchilla pretrained pair (dedicated runs, LR annealed to 0)
#   1p2b2x           the 1.2B 2x-Chinchilla ladder marks from the 8x run (step 46,084).
#                    NOTE: these are MID-SCHEDULE -- LR is still ~75% of peak, NOT annealed. Both arms
#                    sit at the identical point so the Muon-vs-AdamW comparison is self-consistent, but
#                    absolute numbers are NOT comparable to the annealed 1p2b results.
#   520m8x           the 520M @ 8x-Chinchilla pretrained pair (annealed, final step 81,930)
#   1p2b8x           the 1.2B @ 8x-Chinchilla pretrained pair (annealed, final step 184,336)
MODEL=${MODEL:-1p2b}
case "$MODEL" in
  1p2b)
    CKPT_adam=$DATA/runs_1p2b/adam/ckpt_step23042.pt
    CKPT_muon=$DATA/runs_1p2b/muon/ckpt_step23042.pt
    ARCH=llama_1p2b; LOGBASE=$DATA/runs_sft; MICRO=${MICRO:-1}; JP=sft ;;
  1p2b2x)
    CKPT_adam=$DATA/runs_1p2b_8x/adam/ckpt_step46084.pt
    CKPT_muon=$DATA/runs_1p2b_8x/muon/ckpt_step46084.pt
    ARCH=llama_1p2b; LOGBASE=$DATA/runs_sft_1p2b2x; MICRO=${MICRO:-1}; JP=sft1p2b2x ;;
  1p2b8x)
    CKPT_adam=$DATA/runs_1p2b_8x/adam/ckpt_step184336.pt
    CKPT_muon=$DATA/runs_1p2b_8x/muon/ckpt_step184336.pt
    # Muon-RMS 8x base (dedicated run, C4-EN 2.7375); <pre> label mrms8x
    CKPT_mrms8x=$DATA/runs_1p2b_8x/muon_rms/ckpt_step184336.pt
    # coin-flip pretrained 8x bases (partial-Muon), dot-free <pre> labels: cfp01 -> cf_p0.1, cfp05 -> cf_p0.5
    CKPT_cfp01=$DATA/runs_1p2b_8x/cf_p0.1/ckpt_step184336.pt
    CKPT_cfp05=$DATA/runs_1p2b_8x/cf_p0.5/ckpt_step184336.pt
    ARCH=llama_1p2b; LOGBASE=$DATA/runs_sft_1p2b8x; MICRO=${MICRO:-1}; JP=sft1p2b8x ;;
  520m8x)
    CKPT_adam=$DATA/runs_520m/8x_adam/ckpt_step81930.pt
    CKPT_muon=$DATA/runs_520m/8x_muon/ckpt_step81930.pt
    ARCH=llama_520m; LOGBASE=$DATA/runs_sft_520m8x; MICRO=${MICRO:-2}; JP=sft520 ;;
  1p2b1x_cf)
    # coin-flip pretrained 1.2B @ 1x bases (partial-Muon). Spec <pre> uses dot-free labels:
    #   cfp05 -> coinflip_p0.5,  cfp09 -> coinflip_p0.9,  cfanneal -> coinflip_anneal (p:1->0)
    CKPT_cfp01=$DATA/runs_1p2b/coinflip_p0.1/ckpt_step23042.pt
    CKPT_cfp025=$DATA/runs_1p2b/coinflip_p0.25/ckpt_step23042.pt
    CKPT_cfp05=$DATA/runs_1p2b/coinflip_p0.5/ckpt_step23042.pt
    CKPT_cfp075=$DATA/runs_1p2b/coinflip_p0.75/ckpt_step23042.pt
    CKPT_cfp09=$DATA/runs_1p2b/coinflip_p0.9/ckpt_step23042.pt
    CKPT_cfanneal=$DATA/runs_1p2b/coinflip_anneal/ckpt_step23042.pt
    ARCH=llama_1p2b; LOGBASE=$DATA/runs_sft_1p2b_cf; MICRO=${MICRO:-1}; JP=sftcf ;;
  1p2b1x_mrms)
    # Muon-RMS-pretrained 1.2B @ 1x base (Moonlight 0.2*sqrt(max) scaling, LR-2e-3 optimum, C4-EN 2.8947).
    # Spec <pre> = mrms.
    CKPT_mrms=$DATA/runs_1p2b/muon_rms_2e-3/ckpt_step23042.pt
    ARCH=llama_1p2b; LOGBASE=$DATA/runs_sft_1p2b_mrms; MICRO=${MICRO:-1}; JP=sftmrms ;;
  *) echo "unknown MODEL=$MODEL (want: 1p2b | 1p2b2x | 1p2b8x | 520m8x | 1p2b1x_cf | 1p2b1x_mrms)"; exit 1 ;;
esac
# route representative-val retrains to their own dirs so they never clobber the OASST-val originals
if [ "${SFTDATA:-tulu_sft_4k}" != "tulu_sft_4k" ]; then LOGBASE=${LOGBASE}_unifval; JP=${JP}uv; fi
if [ "$CPT" = "1" ]; then LOGBASE=${LOGBASE}_cpt; JP=cpt${JP}; fi
mkdir -p "$LOGBASE" "$DATA/logs" "$DATA/tmp"

GRID=(
  "adam adam 2e-5" "adam adam 5e-5" "adam adam 1e-4"     # AdamW-pretrained + AdamW-SFT (matched)
  "muon muon 2e-4" "muon muon 4e-4" "muon muon 8e-4"     # Muon-pretrained  + Muon-SFT  (matched)
)
[ "$#" -gt 0 ] && GRID=("$@")

for spec in "${GRID[@]}"; do
  set -- $spec; PRE=$1; OPT=$2; LR=$3
  eval CK=\$CKPT_$PRE
  # sftopt in {adam, muon, cf05, cf09}: cfNN -> coin-flip SFT at p(Muon)=0.NN (RMS-matched => AdamW LR
  # scale). Anything else passes straight through as --optimizer <opt>.
  case "$OPT" in
    cf01)   OPTARGS="--optimizer coinflip --muon-prob 0.1" ;;
    cf025)  OPTARGS="--optimizer coinflip --muon-prob 0.25" ;;
    cf05)   OPTARGS="--optimizer coinflip --muon-prob 0.5" ;;
    cf075)  OPTARGS="--optimizer coinflip --muon-prob 0.75" ;;
    cf09)   OPTARGS="--optimizer coinflip --muon-prob 0.9" ;;
    muonrms) OPTARGS="--optimizer muon --muon-scale rms" ;;   # Muon-SFT w/ Moonlight 0.2*sqrt(max) scaling
    *)      OPTARGS="--optimizer ${OPT}" ;;
  esac
  TAG=${PRE}pre_${OPT}${STAGE}_${LR}
  # WARMUP_FRAC (default 0.03) sets the linear-warmup fraction; a non-default value gets a distinct
  # tag suffix _w<pct> (e.g. 0.05 -> _w5) so it never clobbers the default-warmup runs. Threaded via WARM_ARG.
  WARMUP_FRAC=${WARMUP_FRAC:-0.03}
  WARM_ARG="--warmup-frac ${WARMUP_FRAC}"
  WSUF=""; [ "${WARMUP_FRAC}" != "0.03" ] && WSUF="_w$(awk "BEGIN{printf \"%d\", ${WARMUP_FRAC}*100}")"
  TAG=${TAG}${WSUF}
  # SEED (default 0) drives the SFT random seed for seed-variance runs; a non-zero seed gets a distinct
  # tag/dir suffix (_s<seed>) so it never clobbers the seed-0 run. SEED_ARG + SAVE_EP threaded below.
  SEED_ARG=""; [ "${SEED:-0}" != "0" ] && { SEED_ARG="--seed ${SEED}"; TAG=${TAG}_s${SEED}; }
  SAVE_EP="--save-epoch-ckpts ${SAVE_EPOCH_CKPTS:-1}"
  # CPT vs SFT: swap the data/loss/length args (schedule + optimizer + init are shared). CPT = memmap PT
  # data, full-seq LM loss, 1 pass of 2794 steps, C4-EN val (bigger eval window for a low-noise estimate).
  if [ "$CPT" = "1" ]; then
    DATA_ARGS="--cpt 1 --cpt-train-bin $CPT_TRAIN --cpt-val-bin $CPT_VAL --total-steps $CPT_STEPS --epochs 1 --seq-len 4096"
    EVAL_ARGS="--eval-every 100 --eval-batches 200"
  else
    DATA_ARGS="--data-dir $SFT --epochs 2 --pack-mask $PACK_MASK"
    EVAL_ARGS="--eval-every 100 --eval-batches 60"
  fi
  # Muon-SFT keeps its scalar group on AdamW at 5e-5; AdamW-SFT ignores --scalar-lr (single group).
  JG_LINE=""; [ -n "${JOBGROUP:-}" ] && JG_LINE="#BSUB -g ${JOBGROUP}"   # optional job group (concurrency cap)
  bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J ${JP}_${TAG}
$JG_LINE
#BSUB -W 6:00
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=512GB]"
#BSUB -gpu "num=8:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3"
#BSUB -o $DATA/logs/${JP}_${TAG}_%J.out
#BSUB -e $DATA/logs/${JP}_${TAG}_%J.err
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=$DATA/tmp/ind_${JP}_${TAG}_\${LSB_JOBID}
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
cd $RUNDIR
echo "host \$(hostname) ${STAGE} ${PRE}-pretrained + ${OPT}-${STAGE} lr=${LR} \$(date)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ' -
"$BIN/torchrun" --standalone --nproc_per_node=8 train_sft.py \\
  --init-model $CK ${OPTARGS} --lr ${LR} --scalar-lr 5e-5 ${SEED_ARG} ${SAVE_EP} \\
  ${DATA_ARGS} --arch $ARCH \\
  --global-batch 128 --micro-batch $MICRO --grad-clip 1.0 \\
  ${WARM_ARG} \\
  ${EVAL_ARGS} \\
  --log-dir $LOGBASE/${TAG}
EOF
done
bjobs 2>/dev/null | grep -E "JOBID|${JP}_" || true
