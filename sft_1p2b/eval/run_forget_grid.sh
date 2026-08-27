#!/usr/bin/env bash
# Forgetting grid: held-out pretraining-mixture LM loss for every cell of the 7x7 SFT grid, plus the
# seven un-fine-tuned bases. This is the input to Figure 1 (right) -- plot_forget_residual.py parses
# the "MIXVAL <label> mix_val_loss <x>" lines these jobs print out of $DATA/logs/fgtgrid_*.out.
#
#   ./run_forget_grid.sh            # enumerate, chunk, and submit
#   DRYRUN=1 ./run_forget_grid.sh   # print the (ckpt, label) pairs and exit -- submits nothing
#   CHUNK=14 ./run_forget_grid.sh   # evals per job (default 14; ~3h at 26M val tokens each)
#
# Labels are "<base>|<sftopt>|<lr>|s<seed>" for grid cells and "BASE|<base>" for the pre-SFT
# reference, which is the exact format plot_forget_residual.py's regex expects. Do not reformat them.
#
# Coverage: all 49 cells x 3 seeds at 4e-4, plus the eight cells whose val-optimal LR is 8e-4 (the
# whole MuonRMS-PT row and p0.9 x AdamW-SFT; see SFT_LR_COVERAGE.md). Figure 1 uses VARIANT=uniform,
# which reads only the 4e-4 cells; the 8e-4 set additionally serves the allopt/p10opt variants.
set -uo pipefail

# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/python" ] || { echo "no python in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
DATA=$MUON_DATA
RUNDIR=${RUNDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
VAL=${VAL:-$DATA/mix_heldout_val100m/tokens_train.bin}   # in-distribution held-out mixture, disjoint
                                                         # from both PT-train and CPT-train
CHUNK=${CHUNK:-14}
WORK=${WORK:-$DATA/tmp/forget_chunks}
mkdir -p "$WORK" "$DATA/logs"

# base label -> "<pretrain ckpt dir> <SFT run dir> <SFT tag prefix>"
declare -A BASE=(
  [AdamW]="adam runs_sft_unifval adampre"
  [p0.1]="coinflip_p0.1 runs_sft_1p2b_cf_unifval cfp01pre"
  [p0.25]="coinflip_p0.25 runs_sft_1p2b_cf_unifval cfp025pre"
  [p0.5]="coinflip_p0.5 runs_sft_1p2b_cf_unifval cfp05pre"
  [p0.75]="coinflip_p0.75 runs_sft_1p2b_cf_unifval cfp075pre"
  [p0.9]="coinflip_p0.9 runs_sft_1p2b_cf_unifval cfp09pre"
  [p1.0]="muon_rms_2e-3 runs_sft_1p2b_mrms_unifval mrmspre"
)
BORDER=(AdamW p0.1 p0.25 p0.5 p0.75 p0.9 p1.0)   # row order, matching plot_forget_residual.py
OPTS=(adam cf01 cf025 cf05 cf075 cf09 muonrms)   # column order, ditto

# cell_lr <base> <sftopt> -- the val-optimal SFT LR for that cell (SFT_LR_COVERAGE.md)
cell_lr() {
  if [ "$1" = "p1.0" ] || { [ "$1" = "p0.9" ] && [ "$2" = "adam" ]; }; then echo "8e-4"; else echo "4e-4"; fi
}

PAIRS=$WORK/pairs.tsv
: > "$PAIRS"
# the seven pre-SFT bases (the "before" term of the forgetting delta)
for b in "${BORDER[@]}"; do
  read -r ptdir _ _ <<< "${BASE[$b]}"
  printf "%s\tBASE|%s\n" "$DATA/runs_1p2b/$ptdir/ckpt_step23042.pt" "$b" >> "$PAIRS"
done
# the grid: every cell at 4e-4, plus the 8e-4 cells where that is the val optimum
for b in "${BORDER[@]}"; do
  read -r _ rundir prefix <<< "${BASE[$b]}"
  for o in "${OPTS[@]}"; do
    LRS=("4e-4"); best=$(cell_lr "$b" "$o")
    [ "$best" != "4e-4" ] && LRS+=("$best")
    for lr in "${LRS[@]}"; do
      for s in 0 1 2; do
        suf=""; [ "$s" != "0" ] && suf="_s$s"
        printf "%s\t%s|%s|%s|s%s\n" \
          "$DATA/$rundir/${prefix}_${o}sft_${lr}${suf}/sft_final.pt" "$b" "$o" "$lr" "$s" >> "$PAIRS"
      done
    done
  done
done

n=$(wc -l < "$PAIRS")
missing=$(cut -f1 "$PAIRS" | while read -r c; do [ -f "$c" ] || echo "$c"; done | wc -l)
echo "enumerated $n evals ($missing checkpoints not on disk)"
if [ "${DRYRUN:-0}" = "1" ]; then cat "$PAIRS"; exit 0; fi

rm -f "$WORK"/chunk_*
split -l "$CHUNK" -d -a 2 "$PAIRS" "$WORK/chunk_"
for f in "$WORK"/chunk_*; do
  tag=$(basename "$f")
  bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J fgtgrid_${tag}
${JOBGROUP:+#BSUB -g ${JOBGROUP}}
#BSUB -W 3:00
#BSUB -n 1
#BSUB -R "span[hosts=1] rusage[mem=128GB]"
#BSUB -gpu "num=1:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3"
#BSUB -o $DATA/logs/fgtgrid_${tag}_%J.out
#BSUB -e $DATA/logs/fgtgrid_${tag}_%J.err
set -uo pipefail
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
cd $RUNDIR
while IFS=\$'\t' read ck lab; do
  [ -f "\$ck" ] && "$BIN/python" eval_lm_loss.py --ckpt "\$ck" --val-bin $VAL --label "\$lab" || echo "MISSING \$lab"
done < "$f"
echo "ALL DONE ${tag}"
EOF
done
bjobs 2>/dev/null | grep -E "JOBID|fgtgrid_" || true
