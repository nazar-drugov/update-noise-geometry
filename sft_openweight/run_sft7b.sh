#!/usr/bin/env bash
# Qwen2.5-7B SFT on packed 8k tulu-3 -- Moonlight (arXiv:2502.16982) Table 7.
#
#   ./run_sft7b.sh                 # both arms: adamw and muon, at the paper's 2e-5 -> 2e-6 cosine
#   ./run_sft7b.sh muon            # one arm
#   SMOKE=1 ./run_sft7b.sh muon    # 3 steps on the smoke shard, to validate the stack end to end
#   RESUME=1 DEPEND=<jobid> ./run_sft7b.sh muon    # chained continuation (beats the wall clock)
#
# The code is rsynced to a stable path under /proj first: a multi-hour job must not depend on a git
# worktree that may move or be deleted while it runs.
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python and torchrun; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
#   env note: torch 2.11 + transformers 5.10 + flash-attn 2.8
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/torchrun" ] || { echo "no torchrun in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
DATA=$MUON_DATA
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # .../fantastic/sft7b
# Each submission gets its OWN timestamped copy of the code, for two reasons: a job that is still
# pending must not silently pick up edits made after it was submitted, and one invocation must not be
# able to disturb another's code (an earlier version shared a single directory and rsync --delete'd
# it out from under a queued job).
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
RUNROOT=$DATA/code_sft7b/$STAMP
RUNDIR=$RUNROOT/sft_openweight

MODEL=${MODEL:-$DATA/models/Qwen2.5-7B}
SFTDATA=${SFTDATA:-$DATA/tulu_sft_8k_qwen}
LOGBASE=${LOGBASE:-$DATA/runs_sft7b}
WALL=${WALL:-24:00}
JP=${JP:-sft7b}                                       # job/log-file prefix, so parallel experiments
                                                    # (e.g. the pack_mask=1 rerun) stay distinguishable
EPOCHS=${EPOCHS:-2}
GB=${GB:-64}                                        # sequences of 8k per step = 524k tokens
MICRO=${MICRO:-1}
LR=${LR:-2e-5}
MINLR=${MINLR:-2e-6}
EXTRA=${EXTRA:-}
# EXCLUDE="host1 host2" -> an LSF select[] clause that keeps the job off those hosts. Nodes here do
# go bad in ways that look like code bugs: a faulty GPU on one node killed two runs of this sweep
# with "CUDA error: an illegal memory access", on rank 1 both times, while the identical config ran
# fine elsewhere. Excluding the host is faster than rediscovering that.
EXCL_R=""
if [ -n "${EXCLUDE:-}" ]; then
  sel=""
  for h in $EXCLUDE; do sel="${sel:+$sel && }hname!='$h'"; done
  EXCL_R="select[$sel] "
  echo "excluding hosts: $EXCLUDE"
fi

if [ "${SMOKE:-0}" = "1" ]; then
  # Per-JP smoke dir. A shared one is a trap: train_sft7b.py auto-resumes from whatever checkpoint is
  # in out-dir, so a smoke run for a NEW model finds the previous model's ckpt and dies in dcp.load
  # with a size mismatch (hit this going from Qwen3-14B to Qwen3-4B: embed 151936x5120 vs x2560).
  SFTDATA=$DATA/tulu_sft_8k_qwen_smoke; LOGBASE=$DATA/runs_smoke_$JP; WALL=1:00
  GB=8; EXTRA="$EXTRA --max-steps 3 --eval-every 2 --eval-batches 2 --save-every 2 --log-every 1"
fi

mkdir -p "$LOGBASE" "$DATA/logs" "$DATA/tmp" "$RUNDIR"
# data_sft.py lives alongside train_sft7b.py in this package, so one rsync stages everything.
rsync -a "$SRC"/ "$RUNDIR"/
echo "code pinned at $RUNDIR"

ARMS=("$@"); [ $# -eq 0 ] && ARMS=(adamw muon)

for OPT in "${ARMS[@]}"; do
  TAG=$OPT
  DEP=""
  [ -n "${DEPEND:-}" ] && DEP="#BSUB -w \"ended(${DEPEND})\""
  bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J ${JP}_${TAG}
#BSUB -W $WALL
#BSUB -n 1
#BSUB -R "${EXCL_R}span[hosts=1] rusage[mem=768GB]"
#BSUB -gpu "num=8:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3"
#BSUB -o $DATA/logs/${JP}_${TAG}_%J.out
#BSUB -e $DATA/logs/${JP}_${TAG}_%J.err
$DEP
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_CACHE_DIR=$DATA/tmp/ind_${JP}_${TAG}_\${LSB_JOBID}
cd $RUNDIR
echo "host \$(hostname) START \$(date) arm=${TAG} lr=${LR} epochs=${EPOCHS} gb=${GB} resume=${RESUME:-0}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ' -   # dirty-node check
"$BIN/torchrun" --standalone --nproc_per_node=8 train_sft7b.py \\
  --model $MODEL --data-dir $SFTDATA --out-dir $LOGBASE/${TAG} \\
  --optimizer ${OPT} --lr ${LR} --min-lr ${MINLR} \\
  --epochs $EPOCHS --global-batch $GB --micro-batch $MICRO $EXTRA
echo "EXIT=\$? \$(date)"
EOF
done
bjobs -w 2>/dev/null | grep -E "JOBID|${JP}_" || true
