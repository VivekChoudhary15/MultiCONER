#!/usr/bin/env bash
set -Eeuo pipefail
cd /DATA/MultiCONER
RUN_ROOT=logs/run_a5_large_20261118_235848
PREFIX=a5_large_run_a5_large_20261118_235848
PY=.venv/bin/python
note() { echo "[$(date '+%F %T %Z')] $*"; }
trap 'rc=$?; note "ENSEMBLE RECOVERY EXIT status=$rc"' EXIT
exec 9>logs/.training.lock
flock -n 9 || { note "Another runner holds the lock"; exit 1; }
if pgrep -af '[p]ython[^ ]* (.* )?-m src[.]multiconer_ner[.]main' > /dev/null; then
  note "An existing MultiCoNER process is active"; exit 1
fi
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false TQDM_MININTERVAL=30
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0))'
for seed in 1 2 3; do
  [[ -f "models/${PREFIX}_en_seed${seed}/best_model/training_summary.json" ]]
done
for experiment in "${PREFIX}_multi_seed1" "${PREFIX}_multi_seed2" "${PREFIX}_multi_seed3" "${PREFIX}_multi_a5_ensemble"; do
  for root in models outputs runs; do
    [[ ! -e "$root/$experiment" ]] || { note "Refusing to overwrite $root/$experiment"; exit 1; }
  done
done
[[ ! -f "outputs/${PREFIX}_en_a5_ensemble/ensemble_summary.json" ]]
echo "$$" > logs/run_a5_large.pid
note "RECOVERY: keeping all three completed English models; restarting interrupted ensemble inference"
printf '\n--- Ensemble restarted after power cut: %s ---\n' "$(date '+%F %T %Z')" >> "$RUN_ROOT/en/4_ensemble.log"
"$PY" -m src.multiconer_ner.main --language EN-English --model xlm-roberta-large \
  --ensemble-model-dirs "models/${PREFIX}_en_seed1/best_model,models/${PREFIX}_en_seed2/best_model,models/${PREFIX}_en_seed3/best_model" \
  --eval-batch-size 16 --amp --experiment-name "${PREFIX}_en_a5" >> "$RUN_ROOT/en/4_ensemble.log" 2>&1
note "DONE 4_ensemble"
rg 'POOLED' "$RUN_ROOT/en/4_ensemble.log" | tail -n 4 || true
note "Starting original multilingual track"
MODEL=xlm-roberta-large TRAIN_BATCH_SIZE=4 EVAL_BATCH_SIZE=16 ENSEMBLE_BATCH_SIZE=16 \
  TRACK=multi RUN_DIR="$RUN_ROOT/multi" EXPERIMENT_PREFIX="${PREFIX}_multi" \
  bash ./run_a5.sh
note "ALL FINISHED"
