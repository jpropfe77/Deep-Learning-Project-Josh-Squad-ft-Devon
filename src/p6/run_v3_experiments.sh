#!/usr/bin/env bash
# =============================================================================
# run_v3_experiments.sh  -  run the v3 experiments one after another on simurgh
#
#   A  reuse the current model: new k rule + GMM only (no retraining)
#   B  50,000 random patches                      (new baseline)
#   C  50,000 patches, cLHS (quantile strata)     (vs B: sampling design)
#   D  50,000 patches, cLHS (equal-width strata)  (vs C: oversampling extremes)
#   E  16 x 16 patches with E_SAMPLING            (vs C or D: patch size)
#
# Each run writes to its own folder under outputs/ and its own log (run.out).
# A failed run is reported and the next one still starts.
#
# HOW TO RUN (from the project folder):
#   nohup bash run_v3_experiments.sh > runs.out 2>&1 &
#   tail -f runs.out                         (overall progress)
#   tail -f outputs/v3_C_clhs50k/run.out     (one run in detail)
#
# Choose runs:     RUNS="B C" nohup bash run_v3_experiments.sh > runs.out 2>&1 &
# Extra options:   EXTRA="--run_gmm false" ...   (added to every run)
#
# NOTE on run A: it reuses outputs/ae_v2/model_best.pt, which only works with the
# SAME stack (same number of channels) the model was trained on. If you rebuilt the
# stack (e.g. with the soil fill + soil_missing channel), skip A: RUNS="B C D E".
# =============================================================================
set -u
BASE="${BASE:-/home/gojironobackup/jpropfe/ae42b}"
PY="${PY:-python3}"
SCRIPT="${SCRIPT:-$BASE/04_autoencoder_v2.py}"
RUNS="${RUNS:-A B C D E}"
EXTRA="${EXTRA:-}"
A_SOURCE="${A_SOURCE:-$BASE/outputs/ae_v2}"             # folder with the trained model
E_SAMPLING="${E_SAMPLING:---sampling clhs --clhs_strata quantile}"   # set to D's if D wins

cd "$BASE" || { echo "Cannot cd to $BASE"; exit 1; }
stamp() { date "+%Y-%m-%d %H:%M:%S"; }
declare -A STATUS

run() {   # run <label> <out_dir> <args...>
  local label="$1" out="$2"; shift 2
  mkdir -p "$out"
  echo "[$(stamp)] START $label -> $out"
  echo "  $PY $SCRIPT --base_dir $BASE --out_dir $out $* $EXTRA"
  local t0=$SECONDS
  if $PY "$SCRIPT" --base_dir "$BASE" --out_dir "$out" "$@" $EXTRA > "$out/run.out" 2>&1; then
    STATUS[$label]="ok ($(( (SECONDS - t0) / 60 )) min)"
  else
    STATUS[$label]="FAILED (see $out/run.out)"
  fi
  echo "[$(stamp)] END   $label: ${STATUS[$label]}"
}

for R in $RUNS; do
  case "$R" in
    A)
      OUT="$BASE/outputs/v3_A_reuse"
      if [ ! -f "$A_SOURCE/model_best.pt" ]; then
        STATUS[A]="SKIPPED (no $A_SOURCE/model_best.pt)"; echo "${STATUS[A]}"; continue
      fi
      mkdir -p "$OUT"; [ -f "$OUT/model_best.pt" ] || cp "$A_SOURCE/model_best.pt" "$OUT/"
      # same patch settings as the run that trained the model
      run A "$OUT" --reuse_model true --n_patches 10000 --sampling random --patch_size 32 ;;
    B) run B "$BASE/outputs/v3_B_random50k" --sampling random --patch_size 32 ;;
    C) run C "$BASE/outputs/v3_C_clhs50k"   --sampling clhs --clhs_strata quantile --patch_size 32 ;;
    D) run D "$BASE/outputs/v3_D_clhsEW"    --sampling clhs --clhs_strata equal_width --patch_size 32 ;;
    E) run E "$BASE/outputs/v3_E_p16"       $E_SAMPLING --patch_size 16 ;;
    *) echo "Unknown run '$R' (use A B C D E)" ;;
  esac
done

echo
echo "==================== SUMMARY $(stamp) ===================="
for R in $RUNS; do
  case "$R" in
    A) OUT="$BASE/outputs/v3_A_reuse" ;; B) OUT="$BASE/outputs/v3_B_random50k" ;;
    C) OUT="$BASE/outputs/v3_C_clhs50k" ;; D) OUT="$BASE/outputs/v3_D_clhsEW" ;;
    E) OUT="$BASE/outputs/v3_E_p16" ;; *) continue ;;
  esac
  echo "$R: ${STATUS[$R]:-not run}"
  if [ -f "$OUT/selected_k.json" ]; then
    $PY - "$OUT/selected_k.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for m, v in d.items():
    print(f"   {m:7s} k = {v['k_selected']}  (eligible: {v['eligible_k']})")
EOF
  fi
done
