#!/usr/bin/env bash
# Three independent A4 members, then inference-only A5, on one GPU.
# Start detached: RUNNER=run_a5.sh ./start_all_bg.sh
# Each command must succeed before the next starts. Existing experiments are
# never overwritten. Use EXPERIMENT_PREFIX=ens_v2 for a subsequent run.
set -Eeuo pipefail
cd "$(dirname "$(readlink -f "$0")")"

PY="${PY:-.venv/bin/python}"
RUN_DIR="${RUN_DIR:-logs/run_a5_$(date +%Y%m%d_%H%M%S)}"
PREFIX="${EXPERIMENT_PREFIX:-ens}"
EPOCHS="${EPOCHS:-5}"
MODEL="${MODEL:-xlm-roberta-base}"
case "${TRACK:-en}" in
  en) TRACK_ARGS=(--language EN-English) ;;
  multi) TRACK_ARGS=(--multilingual) ;;
  *) echo "Unknown track: $TRACK"; exit 2 ;;
esac
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false TQDM_MININTERVAL=30
# All assets already exist locally: disconnections must not trigger HF requests.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

note() { echo "[$(date '+%F %T %Z')] $*"; }
trap 'rc=$?; note "RUN EXIT status=$rc"' EXIT
run_step() {
  local name=$1; shift
  local log="$RUN_DIR/$name.log"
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

[[ -f kb_index/entries.json ]] || { note "Missing offline KB index"; exit 1; }
for experiment in "${PREFIX}_seed1" "${PREFIX}_seed2" "${PREFIX}_seed3"; do
  for root in models outputs runs; do
    [[ ! -e "$root/$experiment" ]] || {
      note "Refusing to overwrite $root/$experiment; choose a fresh EXPERIMENT_PREFIX"; exit 1;
    }
  done
done
[[ ! -e "outputs/${PREFIX}_a5_ensemble" ]] || { note "Ensemble output already exists"; exit 1; }
"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable; refusing a long CPU run"; print("GPU:", torch.cuda.get_device_name(0))'
nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader
note "git=$(git rev-parse --short HEAD) run_dir=$RUN_DIR epochs=$EPOCHS"
git diff > "$RUN_DIR/source.patch"
cp "$0" "$RUN_DIR/runner.sh"

COMMON=("${TRACK_ARGS[@]}" --model "$MODEL" --epochs "$EPOCHS" --batch-size "${TRAIN_BATCH_SIZE:-16}" --eval-batch-size "${EVAL_BATCH_SIZE:-128}" --amp
        --use-retrieval --kb-index-dir ./kb_index --retrieval-min-score 1.0
        --max-context-entries 3 --skip-low-confidence --kb-train-folds 5
        --noise-training --noise-types typo,swap,drop,insert --coarse-head
        --use-gated-fusion --patience 3)

# Member 1 anchors the comparison to A4. Members 2/3 test a faster-learning
# fusion module; member 3 also uses milder corruption and a lower backbone LR.
# These are hypotheses, not promised improvements; checkpoints use dev F1 only.
run_step 1_seed1 "$PY" -m src.multiconer_ner.main "${COMMON[@]}" \
  --seed 42 --lr 3e-5 --noise-rate 0.3 --fusion-lr-multiplier 1 \
  --experiment-name "${PREFIX}_seed1"
run_step 2_seed2 "$PY" -m src.multiconer_ner.main "${COMMON[@]}" \
  --seed 123 --lr 3e-5 --noise-rate 0.3 --fusion-lr-multiplier 5 \
  --experiment-name "${PREFIX}_seed2"
run_step 3_seed3 "$PY" -m src.multiconer_ner.main "${COMMON[@]}" \
  --seed 2026 --lr 2e-5 --noise-rate 0.2 --fusion-lr-multiplier 5 \
  --experiment-name "${PREFIX}_seed3"
run_step 4_ensemble "$PY" -m src.multiconer_ner.main "${TRACK_ARGS[@]}" --model "$MODEL" \
  --ensemble-model-dirs "models/${PREFIX}_seed1/best_model,models/${PREFIX}_seed2/best_model,models/${PREFIX}_seed3/best_model" \
  --eval-batch-size "${ENSEMBLE_BATCH_SIZE:-32}" --amp --experiment-name "${PREFIX}_a5"

note "ALL FINISHED. Ensemble dev/test metrics: outputs/${PREFIX}_a5_ensemble/"
"$PY" - "$PREFIX" <<'PY'
import json
import sys
from pathlib import Path
prefix = sys.argv[1]
for i in (1, 2, 3):
    name = f"{prefix}_seed{i}"
    summary = json.loads((Path('models') / name / 'best_model/training_summary.json').read_text())
    print(f"{name}: dev_f1={summary['best_dev_f1']:.6f} test_f1={summary['pooled_test_metrics']['overall_f1']:.6f}")
for split in ('dev', 'test'):
    metrics = json.loads((Path('outputs') / f'{prefix}_a5_ensemble' / f'pooled_{split}_metrics.json').read_text())
    print(f"ensemble: {split}_f1={metrics['overall_f1']:.6f}")
PY
