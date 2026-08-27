#!/usr/bin/env bash
# Build mix_tokens_193b for 1.2B @ 8x Chinchilla (needs 193.29B) by EXTENDING the existing 90B corpus:
# keep mix_tokens_90b verbatim, assemble a DISJOINT ~105B delta (deduped against the 90B's documents),
# and concatenate -> 195B. See TRAINING_PLAN_1P2B_8X.md sec 2.
set -uo pipefail
# Point these at your environment before running.
#   MUON_DATA (required) -- root holding the corpora, checkpoints and job logs.
#   MUON_BIN  (optional) -- bin/ of the env holding python; defaults to whichever
#                          python is on PATH, which is correct inside an activated conda env.
: "${MUON_DATA:?set MUON_DATA to your data root (corpora, checkpoints, logs)}"
BIN=${MUON_BIN:-$(dirname "$(command -v python || echo /nonexistent/python)")}
[ -x "$BIN/python" ] || { echo "no python in '$BIN' -- set MUON_BIN to your env's bin/" >&2; exit 1; }
D=$MUON_DATA
SCR=$D/mix_24b_build                 # tokenize/assemble/verify/hash_bin_docs live here
RAW=$D/mix_193b_build/raw
DELTA=$D/mix_193b_build/delta
OUT=$D/mix_tokens_193b
HASHES=$D/mix_90b_dochashes.npy
DELTA_TOK=105000000000               # 90B + 105B = 195B >= 193.29B needed (0.9% headroom, no wrap)
mkdir -p "$RAW" "$DELTA" "$OUT" "$D/logs"

bsub <<EOF
#!/bin/bash
#BSUB -q normal
#BSUB -G ${LSF_GROUP:-your_lsf_group}
#BSUB -J mix_193b
#BSUB -W 24:00
#BSUB -n 32
#BSUB -R "span[hosts=1] rusage[mem=256GB]"
#BSUB -o $D/logs/mix_193b_%J.out
#BSUB -e $D/logs/mix_193b_%J.err
set +u; source \$HOME/.bashrc >/dev/null 2>&1 || true; set -uo pipefail
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
echo "host \$(hostname) START \$(date) ulimit -f=\$(ulimit -f) HF_TOKEN=\${HF_TOKEN:+present}"
cd $SCR

echo "===== STAGE 0: hash the 90B corpus's documents (for cross-build dedup) ====="
if [ -f "$HASHES" ]; then echo "  $HASHES exists, skipping"; else
  $BIN/python -u hash_bin_docs.py --bin $D/mix_tokens_90b/tokens_train.bin --out $HASHES \
    || { echo STAGE0_FAIL; exit 1; }
fi

echo "===== STAGE 1: tokenize ~131B raw for a 105B delta (margin 1.25, fresh seed) ====="
$BIN/python -u tokenize_mixture.py --out-dir "$RAW" --total-tokens $DELTA_TOK --margin 1.25 \\
  --sources dclm,starcoder,proofpile --seed 999 --poll 60 --stall 900 || { echo STAGE1_FAIL; exit 1; }

echo "===== STAGE 2: assemble the delta, EXCLUDING every 90B document (disjoint) ====="
$BIN/python -u assemble_mixture.py --raw-dir "$RAW" --out-dir "$DELTA" --total-tokens $DELTA_TOK \\
  --seed 4321 --exclude-hashes "$HASHES" || { echo STAGE2_FAIL; exit 1; }

echo "===== STAGE 3: verify the delta's mixture ====="
$BIN/python -u verify_mixture.py --out-dir "$DELTA" --total-tokens $DELTA_TOK || echo "  (verify warnings noted)"

echo "===== STAGE 4: concatenate 90B + delta -> 193B (needs unlimited fsize; batch has it) ====="
cat $D/mix_tokens_90b/tokens_train.bin "$DELTA/tokens_train.bin" > "$OUT/tokens_train.bin" || { echo STAGE4_FAIL; exit 1; }
SZ=\$(stat -c%s "$OUT/tokens_train.bin"); echo "  final bin: \$SZ bytes = \$((SZ/4)) tokens"

echo "===== STAGE 5a: integrity - prove the full 195B corpus has ZERO duplicate documents ====="
$BIN/python -u hash_bin_docs.py --bin "$OUT/tokens_train.bin" \\
  --out "$D/mix_193b_build/final_dochashes.npy" --assert-unique || { echo STAGE5_DUPS; exit 1; }

echo "===== STAGE 5b: prove the corpus is >= the 8x budget (no epoch wrap) ====="
$BIN/python -u - <<PY
import os
need=184336*256*4096
tot=os.path.getsize("$OUT/tokens_train.bin")//4
print(f"final tokens={tot:,}  needed={need:,}  headroom={100*(tot-need)/need:.2f}%")
assert tot>=need, "CORPUS SMALLER THAN 8x BUDGET -- would epoch-wrap!"
print("PASS: corpus >= 8x budget, no epoch wrap")
PY
echo "ALL DONE \$(date)"
EOF
