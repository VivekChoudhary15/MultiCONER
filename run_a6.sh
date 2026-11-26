#!/usr/bin/env bash
# Transfer from pooled A3, drop context during training, then pooled A5 inference.
# RUNNER=run_a6.sh ./start_all_bg.sh
set -Eeuo pipefail
cd "$(dirname "$(readlink -f "$0")")"
PY="${PY:-.venv/bin/python}"
RUN_DIR="${RUN_DIR:-logs/run_a6_$(date +%Y%m%d_%H%M%S)}"
PREFIX="${EXPERIMENT_PREFIX:-a6_transfer}"
EPOCHS="${EPOCHS:-2}"
SOURCE="${INIT_FROM:-models/a1a2a3_multi/best_model}"
ENSEMBLE_NAME="${ENSEMBLE_NAME:-ens_a5_multi}"
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export TQDM_MININTERVAL=30 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
note() { echo "[$(date '+%F %T %Z')] $*"; }
trap 'rc=$?; note "RUN EXIT status=$rc"' EXIT
run_step() {
  local name=$1; shift
  local log="$RUN_DIR/$name.log"
  note "START $name -> $log"
  printf '%q ' "$@" > "$log"
  printf '\n' >> "$log"
  if "$@" >> "$log" 2>&1; then
    note "DONE $name"
    rg 'Initial checkpoint dev F1|Training complete|POOLED' "$log" | tail -n 5 || true
  else
    local rc=$?
    note "FAIL $name exit=$rc"
    tail -n 15 "$log"
    return "$rc"
  fi
}
for experiment in "${PREFIX}_en" "${PREFIX}_multi"; do
  for root in models outputs runs; do
    [[ ! -e "$root/$experiment" ]] || { note "Refusing to overwrite $root/$experiment"; exit 1; }
  done
done
[[ ! -e "outputs/${ENSEMBLE_NAME}_ensemble" ]] || { note "Ensemble output exists"; exit 1; }
[[ -f "$SOURCE/model.safetensors" && -f kb_index/entries.json ]] || { note "Missing source or KB"; exit 1; }
"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
note "git=$(git rev-parse --short HEAD) source=$SOURCE epochs=$EPOCHS"
git diff > "$RUN_DIR/source.patch"
cp "$0" "$RUN_DIR/runner.sh"
COMMON=(--init-from "$SOURCE" --epochs "$EPOCHS" --lr 1e-5 --seed 42
        --batch-size 16 --eval-batch-size 128 --amp --patience 2
        --no-save-optimizer-state --use-retrieval --kb-index-dir ./kb_index
        --retrieval-min-score 1.0 --max-context-entries 3 --skip-low-confidence
        --kb-train-folds 5 --noise-training --noise-rate 0.2
        --noise-types typo,swap,drop,insert --noise-lambda-kl 0.5
        --noise-lambda-context 0 --context-dropout 0.3
        --no-coarse-head --no-use-gated-fusion)
# The historical A3 checkpoint did not serialize its coarse head. Transfer the
# backbone, fine classifier and CRF that actually produced its reported scores.
run_step 1_transfer_en "$PY" -m src.multiconer_ner.main --language EN-English \
  "${COMMON[@]}" --experiment-name "${PREFIX}_en"
run_step 2_transfer_multi "$PY" -m src.multiconer_ner.main --multilingual \
  "${COMMON[@]}" --experiment-name "${PREFIX}_multi"
# Complete the missing multilingual ensemble using already trained pooled
# checkpoints. Fixed equal weights; test labels do not select members/weights.
run_step 3_a5_multi "$PY" -m src.multiconer_ner.main --multilingual \
  --ensemble-model-dirs models/a2_multi_kfold/best_model,models/a1a2a3_multi/best_model,models/a1a2a3a4_multi/best_model \
  --eval-batch-size 64 --amp --experiment-name "$ENSEMBLE_NAME"
"$PY" scripts/results_table.py
note "ALL FINISHED. Transfer results: outputs/${PREFIX}_{en,multi}; pooled A5: outputs/${ENSEMBLE_NAME}_ensemble"
