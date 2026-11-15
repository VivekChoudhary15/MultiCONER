#!/usr/bin/env bash
# Stage A4 run: A2 retrieval (filtered, K-fold train context) + A3 noise-robust
# training + A4 gated fusion of retrieved context.
# Normally started via:  RUNNER=run_a4.sh ./start_all_bg.sh
# (survives closing the terminal). Foreground: ./run_a4.sh
#
# Steps (sequential, one GPU):
#   1_a4_en     EN-English, A1+A2+A3+A4 (quick check, ~30 min)
#   2_a4_multi  all 12 languages, A1+A2+A3+A4 (~5 h)
# Compare with: A3-EN 0.6409, A3-multi 0.7202 (pooled test F1)
# A4 v1 (logs/run_a4_20261115_024424): gate collapsed to 0 and multi stopped early
# after 2 epochs; v2 uses per-token attention fusion and epoch-based patience.
#
# Each step's full output -> $RUN_DIR/<step>.log; summary -> stdout (master.log).
# Env: PY=.venv/bin/python  GPU=0  RUN_DIR=logs/run_a4_<ts>  SKIP="1_a4_en"
#      MIN_SCORE=1.0  MAX_ENTRIES=3  FOLDS=5  NOISE_RATE=0.3  NOISE_TYPES=typo,swap,drop,insert
#      GATE_HIDDEN=256
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"

PY="${PY:-.venv/bin/python}"
RUN_DIR="${RUN_DIR:-logs/run_a4_$(date +%Y%m%d_%H%M%S)}"
SKIP="${SKIP:-}"
MIN_SCORE="${MIN_SCORE:-1.0}"
MAX_ENTRIES="${MAX_ENTRIES:-3}"
FOLDS="${FOLDS:-5}"
NOISE_RATE="${NOISE_RATE:-0.3}"
NOISE_TYPES="${NOISE_TYPES:-typo,swap,drop,insert}"
GATE_HIDDEN="${GATE_HIDDEN:-256}"
mkdir -p "$RUN_DIR"

export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TQDM_MININTERVAL=30

COMMON=(--epochs 5 --batch-size 16 --eval-batch-size 128 --amp)
A2_ARGS=(--use-retrieval --kb-index-dir ./kb_index
         --retrieval-min-score "$MIN_SCORE" --max-context-entries "$MAX_ENTRIES"
         --skip-low-confidence --kb-train-folds "$FOLDS" "${COMMON[@]}")
A3_ARGS=(--noise-training --noise-rate "$NOISE_RATE" --noise-types "$NOISE_TYPES"
         --coarse-head)
A4_ARGS=(--use-gated-fusion --gated-fusion-hidden "$GATE_HIDDEN")

note() { echo "[$(date '+%F %T')] $*"; }

run_step() {   # run_step <name> <cmd...>
  local name=$1; shift
  local log="$RUN_DIR/$name.log"
  if [[ " $SKIP " == *" $name "* ]]; then note "SKIP  $name"; return 0; fi
  note "START $name  ->  $log"
  { echo "=== $(date) | host $(hostname) | GPU $CUDA_VISIBLE_DEVICES | git $(git rev-parse --short HEAD)$(git diff --quiet || echo '+local-changes')"
    echo "=== $*"; } > "$log"
  local t0=$SECONDS
  "$@" >> "$log" 2>&1
  local rc=$?
  local mins=$(( (SECONDS - t0) / 60 ))
  if [[ $rc -eq 0 ]]; then
    note "DONE  $name  (${mins} min)"
    grep -E "POOLED test|test -> precision" "$log" | sed 's/^/        /' | tail -n 13
  else
    note "FAIL  $name  exit=$rc  (${mins} min) -- last lines of $log:"
    tail -n 25 "$log" | sed 's/^/        /'
  fi
  return $rc
}

if [[ ! -f kb_index/entries.json ]]; then
  note "kb_index/entries.json missing -- build the KB first (scripts/build_kb.py)."; exit 1
fi
note "Run directory: $RUN_DIR   (PID $$)   min_score=$MIN_SCORE max_entries=$MAX_ENTRIES folds=$FOLDS noise=$NOISE_RATE/$NOISE_TYPES gate_hidden=$GATE_HIDDEN"

run_step 1_a4_en "$PY" -m src.multiconer_ner.main --language EN-English \
  "${A2_ARGS[@]}" "${A3_ARGS[@]}" "${A4_ARGS[@]}" --experiment-name a1a2a3a4_en
EN_RC=$?

run_step 2_a4_multi "$PY" -m src.multiconer_ner.main --multilingual \
  "${A2_ARGS[@]}" "${A3_ARGS[@]}" "${A4_ARGS[@]}" --experiment-name a1a2a3a4_multi
MULTI_RC=$?

note "ALL FINISHED. exit codes: a4_en=$EN_RC a4_multi=$MULTI_RC"
note "Models: models/{a1a2a3a4_en,a1a2a3a4_multi}  Predictions: outputs/<same>  TensorBoard: runs/"
