#!/usr/bin/env bash
# Downstream eval of the four fine-tuned 1.2B models (Moonlight Table 6): MMLU 0-shot CoT, HumanEval
# Pass@1, MBPP Pass@1, GSM8K 5-shot. FMS-native generation (no HF export). See EVAL_PLAN.md.
#
#   ./run_eval_sft.sh                       # all 4 models x 4 benchmarks, one bsub job
#   ./run_eval_sft.sh muonpre_muonsft_8e-4  # a subset of models
#   BENCH="gsm8k mmlu" ./run_eval_sft.sh    # a subset of benchmarks
#   SMOKE=1 ./run_eval_sft.sh muonpre_muonsft_8e-4  # 32 problems/bench, to validate the harness
#
# Runs on a compute node (internet for `datasets` download; login nodes have none). Greedy, DDP over 8
# GPUs. Writes out/<bench>_<tag>.json, then aggregates into EVAL_RESULTS.md.
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python and torchrun; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/torchrun" ] || { echo "no torchrun in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
DATA=$MUON_DATA
# RUNDIR = the checkout this script lives in, so the job runs THIS eval_*.py (they import fantastic/*
# relative to their own __file__). Override with RUNDIR=... if needed.
RUNDIR=${RUNDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
SFTDIR=${SFTDIR:-runs_sft}                 # base dir holding <tag>/sft_final.pt (e.g. runs_sft_1p2b_cf)
ARCH=${ARCH:-llama_1p2b}
OUT=$DATA/$SFTDIR/eval_out
mkdir -p "$OUT" "$DATA/logs" "$DATA/tmp"

# the four bracketed 2x2 winners (SFT_RESULTS.md): each cell at its own swept-optimum LR
MODELS=("$@"); [ $# -eq 0 ] && MODELS=(muonpre_muonsft_8e-4 adampre_muonsft_1.6e-3 muonpre_adamsft_1e-4 adampre_adamsft_4e-4)
BENCH=${BENCH:-"gsm8k mmlu humaneval mbpp"}
CAP=""; [ "${SMOKE:-0}" = "1" ] && CAP="--max-problems 32"

JG_LINE=""; [ -n "${JOBGROUP:-}" ] && JG_LINE="#BSUB -g ${JOBGROUP}"   # optional job group (concurrency cap)
bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J sfteval
$JG_LINE
#BSUB -W 16:00
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=${MEM:-512}GB]"
#BSUB -gpu "num=${GPUS:-8}:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3"
#BSUB -o $DATA/logs/sfteval_%J.out
#BSUB -e $DATA/logs/sfteval_%J.err
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_CACHE_DIR=$DATA/tmp/ind_sfteval_\${LSB_JOBID}
cd $RUNDIR
echo "host \$(hostname) START \$(date) models='${MODELS[*]}' bench='$BENCH' smoke=${SMOKE:-0}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ' -

# freeze the GSM8K few-shot exemplars once (needs internet; idempotent)
"$BIN/python" make_gsm8k_fewshot.py || { echo "fewshot draw FAILED"; exit 1; }
# freeze the BBH 3-shot CoT prompts once (needs internet; idempotent). MATH 4-shot is embedded in-code.
case " $BENCH " in *" bbh "*) "$BIN/python" make_bbh_fewshot.py || { echo "bbh prompts FAILED"; exit 1; } ;; esac

for tag in ${MODELS[*]}; do
  CK=$DATA/$SFTDIR/\${tag}/sft_final.pt
  [ -f "\$CK" ] || { echo "MISSING ckpt \$CK -- skipping \$tag"; continue; }
  for b in $BENCH; do
    case \$b in
      gsm8k)     SCRIPT=eval_gsm8k.py ;;
      mmlu)      SCRIPT=eval_mmlu_cot.py ;;
      humaneval) SCRIPT=eval_humaneval.py ;;
      mbpp)      SCRIPT=eval_mbpp.py ;;
      bbh)       SCRIPT=eval_bbh.py ;;
      math)      SCRIPT=eval_math.py ;;
      *) echo "unknown bench \$b"; continue ;;
    esac
    echo "===== \$tag / \$b ====="
    "$BIN/torchrun" --standalone --nproc_per_node=${GPUS:-8} \$SCRIPT \\
      --ckpt "\$CK" --arch $ARCH --tag "\$tag" \\
      --result $OUT/\${b}_\${tag}.json $CAP || echo "FAILED \$tag/\$b"
  done
done

echo "===== aggregate ====="
"$BIN/python" aggregate_eval.py --dir $OUT --out $OUT/grid_auto.md
echo "ALL DONE \$(date)"
EOF
bjobs 2>/dev/null | grep -E "JOBID|sfteval" || true
