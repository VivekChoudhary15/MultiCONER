#!/usr/bin/env bash
# Recover the original pipeline after the 2026-11-19 system interruption.
# Seed 2 had no full trainer checkpoint, so rerun it with the original seed.
set -Eeuo pipefail
cd /DATA/MultiCONER
RUN_ROOT=logs/run_a5_large_20261118_235848
PREFIX=a5_large_run_a5_large_20261118_235848
PY=.venv/bin/python
note() { echo "[$(date '+%F %T %Z')] $*"; }
trap 'rc=$?; note "RECOVERY EXIT status=$rc"' EXIT

# Hold the same lock as start_all_bg.sh for the whole recovered pipeline.
exec 9>logs/.training.lock
flock -n 9 || { note "Another training runner holds the lock"; exit 1; }
if pgrep -af '[p]ython[^ ]* (.* )?-m src[.]multiconer_ner[.]main' > /dev/null; then
  note "An existing MultiCoNER process is active; refusing a duplicate"
  exit 1
fi
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false TQDM_MININTERVAL=30
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0))'
[[ -f "models/${PREFIX}_en_seed1/best_model/training_summary.json" ]]
for experiment in "${PREFIX}_en_seed3" "${PREFIX}_en_a5_ensemble" \
                  "${PREFIX}_multi_seed1" "${PREFIX}_multi_seed2" "${PREFIX}_multi_seed3" \
                  "${PREFIX}_multi_a5_ensemble"; do
  for root in models outputs runs; do
    [[ ! -e "$root/$experiment" ]] || { note "Refusing to overwrite $root/$experiment"; exit 1; }
  done
done
[[ ! -e "outputs/${PREFIX}_en_seed2" ]]
[[ -d "models/${PREFIX}_en_seed2/best" ]]
[[ ! -e "$RUN_ROOT/en/3_seed3.log" ]]

archive="$RUN_ROOT/interrupted_seed2_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$archive/models" "$archive/runs"
cp "$RUN_ROOT/master.log" "$archive/master.log"
cp logs/run_a5_large.pid "$archive/original.pid"
mv "$RUN_ROOT/en/2_seed2.log" "$archive/2_seed2.log"
mv "models/${PREFIX}_en_seed2" "$archive/models/"
mv "runs/${PREFIX}_en_seed2" "$archive/runs/"
echo "$$" > logs/run_a5_large.pid
note "RECOVERY: machine rebooted after seed2 log stopped at 01:39 IST; interrupted artifacts archived in $archive"
note "Keeping completed en seed1; restarting en seed2 with original settings and continuing the original pipeline"

run_step() {
  local name=$1; shift
  local log="$RUN_ROOT/en/$name.log"
  [[ ! -e "$log" ]] || { note "Refusing to overwrite $log"; return 1; }
  note "START $name -> $log"
  printf '%q ' "$@" > "$log"
  printf '\n' >> "$log"
  local started=$SECONDS
  if "$@" >> "$log" 2>&1; then
    note "DONE $name ($(( (SECONDS-started)/60 )) min)"
    rg 'Training complete|POOLED|\[A4\] dev gates' "$log" | tail -n 6 || true
  else
    local rc=$?
    note "FAIL $name exit=$rc; dependent steps will not run"
    tail -n 30 "$log"
    return "$rc"
  fi
}
COMMON=(--language EN-English --model xlm-roberta-large --epochs 5
        --batch-size 4 --eval-batch-size 16 --amp
        --use-retrieval --kb-index-dir ./kb_index --retrieval-min-score 1.0
        --max-context-entries 3 --skip-low-confidence --kb-train-folds 5
        --noise-training --noise-types typo,swap,drop,insert --coarse-head
        --use-gated-fusion --patience 3)
run_step 2_seed2 "$PY" -m src.multiconer_ner.main "${COMMON[@]}" \
  --seed 123 --lr 3e-5 --noise-rate 0.3 --fusion-lr-multiplier 5 \
  --experiment-name "${PREFIX}_en_seed2"
run_step 3_seed3 "$PY" -m src.multiconer_ner.main "${COMMON[@]}" \
  --seed 2026 --lr 2e-5 --noise-rate 0.2 --fusion-lr-multiplier 5 \
  --experiment-name "${PREFIX}_en_seed3"
run_step 4_ensemble "$PY" -m src.multiconer_ner.main --language EN-English --model xlm-roberta-large \
  --ensemble-model-dirs "models/${PREFIX}_en_seed1/best_model,models/${PREFIX}_en_seed2/best_model,models/${PREFIX}_en_seed3/best_model" \
  --eval-batch-size 16 --amp --experiment-name "${PREFIX}_en_a5"

note "Starting original multilingual track"
MODEL=xlm-roberta-large TRAIN_BATCH_SIZE=4 EVAL_BATCH_SIZE=16 ENSEMBLE_BATCH_SIZE=16 \
  TRACK=multi RUN_DIR="$RUN_ROOT/multi" EXPERIMENT_PREFIX="${PREFIX}_multi" \
  bash ./run_a5.sh

"$PY" - "$PREFIX" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean
print("Training track | Test split | Macro F1 (%) | Micro F1 (%)")
for track, split, filename in [
    ("en", "English", "EN-English/test_metrics.json"),
    ("multi", "English", "EN-English/test_metrics.json"),
    ("multi", "12-language pool", "pooled_test_metrics.json"),
]:
    root = Path("outputs") / f"{sys.argv[1]}_{track}_a5_ensemble"
    scores = json.loads((root / filename).read_text())
    macro = mean(entity["f1"] for entity in scores["by_type"].values())
    print(f"{track} | {split} | {100 * macro:.2f} | {100 * scores['overall_f1']:.2f}")
PY
note "ALL FINISHED"
