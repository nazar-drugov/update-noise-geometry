#!/usr/bin/env bash
# Downstream eval of the Qwen2.5-7B SFT arms (Moonlight Table 7): MMLU 0-shot CoT, HumanEval Pass@1,
# MBPP Pass@1, GSM8K 5-shot EM. HuggingFace generation, greedy, data-parallel over 8 GPUs.
#
#   ./run_eval7b.sh                          # both SFT arms (adamw, muon), all 4 benchmarks
#   ./run_eval7b.sh muon                     # one arm
#   ./run_eval7b.sh instruct base            # reference models (harness sanity check)
#   BENCH="gsm8k mmlu" ./run_eval7b.sh muon  # a subset of benchmarks
#   SMOKE=1 ./run_eval7b.sh instruct         # 64 problems/bench, to validate the harness
#
# Model names resolve to:
#   adamw|muon -> $RUNS/<arm>/hf_final   (train_sft7b.py's consolidated export)
#   instruct   -> Qwen2.5-7B-Instruct    (published scores exist -> tells "harness broken" from
#                                         "SFT bad"; NOT part of Table 7)
#   base       -> Qwen2.5-7B             (the un-finetuned starting point)
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python and torchrun; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/torchrun" ] || { echo "no torchrun in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
DATA=$MUON_DATA
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}   # pin this submission's code (see run_sft7b.sh)
RUNDIR=$DATA/code_sft7b/$STAMP/sft_openweight/eval
RUNS=${RUNS:-$DATA/runs_sft7b}
OUT=${OUT:-$RUNS/eval_out}
# Smoke runs score only --max-problems items; keep them OUT of the real results directory so a
# 64-problem number can never be mistaken for (or aggregated alongside) a full-test-set one.
[ "${SMOKE:-0}" = "1" ] && OUT=$RUNS/eval_out_smoke
BENCH=${BENCH:-"gsm8k mmlu humaneval mbpp"}   # also available: math bbh (Tulu-3 Table 23 protocol)
BS=${BS:-32}
CAP=""; [ "${SMOKE:-0}" = "1" ] && CAP="--max-problems 64"

mkdir -p "$OUT" "$DATA/logs" "$DATA/tmp" "$RUNDIR"
rsync -a "$SRC"/ "$RUNDIR"/

MODELS=("$@"); [ $# -eq 0 ] && MODELS=(adamw muon)

# resolve a name to a model directory
#   <arm>          -> $RUNS/<arm>/hf_final
#   <arm>@<tag>    -> $RUNS/<arm>/hf_<tag>     e.g. adamw@epoch1
#   /abs/path      -> itself
resolve() {
  case "$1" in
    instruct) echo "$DATA/models/Qwen2.5-7B-Instruct" ;;
    base)     echo "$DATA/models/Qwen2.5-7B" ;;
    /*)       echo "$1" ;;
    *@*)      echo "$RUNS/${1%@*}/hf_${1#*@}" ;;
    *)        echo "$RUNS/$1/hf_final" ;;
  esac
}

for tag in "${MODELS[@]}"; do
  MDIR=$(resolve "$tag")
  bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J ev7b_${tag}
#BSUB -W 12:00
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=512GB]"
#BSUB -gpu "num=8:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3"
#BSUB -o $DATA/logs/ev7b_${tag}_%J.out
#BSUB -e $DATA/logs/ev7b_${tag}_%J.err
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
# Baked in at submission time. BBH calls load_dataset() once per subtask (27 of them) on every rank,
# so a fan-out of N jobs makes 216*N HF API calls within a few minutes and earns a 429 -- which is a
# mid-run crash, after the model is loaded and some subtasks are already scored. Warm the cache once
# (serially, on the login node) and submit with HF_HUB_OFFLINE=1 so the jobs never call the API.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-0}
cd $RUNDIR
echo "host \$(hostname) START \$(date) model=$MDIR bench='$BENCH' smoke=${SMOKE:-0}"
if [ ! -d "$MDIR" ]; then echo "MISSING model dir $MDIR"; exit 1; fi
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ' -

"$BIN/python" make_gsm8k_fewshot.py || { echo "fewshot draw FAILED"; exit 1; }

for b in $BENCH; do
  case \$b in
    gsm8k)     S=eval_gsm8k.py ;;
    mmlu)      S=eval_mmlu_cot.py ;;
    humaneval) S=eval_humaneval.py ;;
    mbpp)      S=eval_mbpp.py ;;
    math)      S=eval_math.py ;;
    bbh)       S=eval_bbh.py ;;
    *) echo "unknown bench \$b"; continue ;;
  esac
  echo "=== \$b ($tag) \$(date) ==="
  "$BIN/torchrun" --standalone --nproc_per_node=8 \$S \\
    --model $MDIR --batch-size $BS $CAP \\
    --result $OUT/\${b}_${tag}.json --tag $tag || echo "\$b FAILED"
done
echo "END \$(date)"
"$BIN/python" aggregate.py --out-dir $OUT || true
EOF
done
bjobs -w 2>/dev/null | grep -E "JOBID|ev7b_" || true
