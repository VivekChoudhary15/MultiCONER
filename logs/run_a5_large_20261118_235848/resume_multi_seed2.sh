#!/usr/bin/env bash
set -Eeuo pipefail
cd /DATA/MultiCONER
RUN_ROOT=logs/run_a5_large_20261118_235848
PREFIX=a5_large_run_a5_large_20261118_235848_multi
PY=.venv/bin/python
note() { echo "[$(date '+%F %T %Z')] $*"; }
trap 'rc=$?; note "SEED2 RECOVERY EXIT status=$rc"' EXIT
exec 9>logs/.training.lock
flock -n 9 || { note "Another runner holds the lock"; exit 1; }
if pgrep -f '[p]ython[^ ]* (.* )?-m src[.]multiconer_ner[.]main' > /dev/null; then
  note "An existing MultiCoNER process is active"; exit 1
fi
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false TQDM_MININTERVAL=30
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0))'
[[ -f "models/${PREFIX}_seed1/best_model/training_summary.json" ]]
[[ -f "models/${PREFIX}_seed2/epoch3/trainer_state.pt" ]]
[[ ! -e "models/${PREFIX}_seed2/best_model" ]]
for root in models outputs runs; do
  [[ ! -e "$root/${PREFIX}_seed3" ]] || { note "Already exists: $root/${PREFIX}_seed3"; exit 1; }
done
[[ ! -e "outputs/${PREFIX}_a5_ensemble" ]]
# Keep the interrupted epoch's best weights for inspection before replaying it.
archive="$RUN_ROOT/multi/seed2_best_before_resume_$(date +%Y%m%d_%H%M%S)"
if [[ -d "models/${PREFIX}_seed2/best" ]]; then
  mv "models/${PREFIX}_seed2/best" "$archive"
fi
echo "$$" > logs/run_a5_large.pid
note "Resuming seed2 from epoch3 (step 128118); interrupted epoch4 best archived at $archive"
run_step() {
  local name=$1; shift
  local log="$RUN_ROOT/multi/$name.log"
  note "START $name -> $log"
  printf '\n--- Recovery %s ---\n' "$(date '+%F %T %Z')" >> "$log"
  printf '%q ' "$@" >> "$log"
  printf '\n' >> "$log"
  if "$@" >> "$log" 2>&1; then
    note "DONE $name"
  else
    local rc=$?
    note "FAIL $name exit=$rc; dependent steps will not run"
    return "$rc"
  fi
}
COMMON=(--multilingual --model xlm-roberta-large --epochs 5
        --batch-size 4 --eval-batch-size 16 --amp
        --use-retrieval --kb-index-dir ./kb_index --retrieval-min-score 1.0
        --max-context-entries 3 --skip-low-confidence --kb-train-folds 5
        --noise-training --noise-types typo,swap,drop,insert --coarse-head
        --use-gated-fusion --patience 3)
run_step 2_seed2 "$PY" -m src.multiconer_ner.main "${COMMON[@]}" \
  --seed 123 --lr 3e-5 --noise-rate 0.3 --fusion-lr-multiplier 5 \
  --experiment-name "${PREFIX}_seed2" --resume-from "models/${PREFIX}_seed2/epoch3"
run_step 3_seed3 "$PY" -m src.multiconer_ner.main "${COMMON[@]}" \
  --seed 2026 --lr 2e-5 --noise-rate 0.2 --fusion-lr-multiplier 5 \
  --experiment-name "${PREFIX}_seed3"
run_step 4_ensemble "$PY" -m src.multiconer_ner.main --multilingual --model xlm-roberta-large \
  --ensemble-model-dirs "models/${PREFIX}_seed1/best_model,models/${PREFIX}_seed2/best_model,models/${PREFIX}_seed3/best_model" \
  --eval-batch-size 16 --amp --experiment-name "${PREFIX}_a5"
note "ALL FINISHED"
