#!/usr/bin/env bash
# Launch from the repository root: RUNNER=run_a5_large.sh ./start_all_bg.sh
set -Eeuo pipefail
cd "$(dirname "$(readlink -f "$0")")"
run_root="${RUN_DIR:-logs/run_a5_large_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$run_root"
cp "$0" "$run_root/runner.sh"
prefix="${EXPERIMENT_PREFIX:-a5_large_$(basename "$run_root")}"
export MODEL=xlm-roberta-large
# The clean and noisy training passes both retain activations for backprop.
export TRAIN_BATCH_SIZE=4 EVAL_BATCH_SIZE=16 ENSEMBLE_BATCH_SIZE=16
for track in en multi; do
  echo "Starting $track: three $MODEL members and ensemble evaluation"
  TRACK="$track" RUN_DIR="$run_root/$track" EXPERIMENT_PREFIX="${prefix}_${track}" bash ./run_a5.sh
done
"${PY:-.venv/bin/python}" - "$prefix" <<'PY'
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
