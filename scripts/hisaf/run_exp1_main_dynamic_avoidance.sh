#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

"${HISAF_PY}" scripts/hisaf/prepare_exp1_model_registry.py

EXP1_LABELS_FILE="configs/eval/exp1_model_labels.txt"
if [ ! -f "$EXP1_LABELS_FILE" ]; then
  echo "[ERROR] missing $EXP1_LABELS_FILE"
  exit 1
fi

MODEL_LABELS="${MODEL_LABELS:-$(cat "$EXP1_LABELS_FILE")}"
BASELINE_LABEL="${BASELINE_LABEL:-final8000}"

SCENARIOS="${SCENARIOS:-1,2,3,4,5,6,7,8}"
NUM_ENVS="${NUM_ENVS:-2048}"
EVAL_STEPS="${EVAL_STEPS:-1000}"
ROUNDS="${ROUNDS:-5}"
FORCE_EVAL="${FORCE_EVAL:-1}"

EXP1_MODE="${EXP1_MODE:-high}"
EXP1_STAMP="$(date +%Y%m%d_%H%M%S)"
SUITE_ROOT="${SUITE_ROOT:-outputs/eval_suites/suite_${EXP1_STAMP}_exp1_main_dynamic_avoidance}"

export MODEL_LABELS
export BASELINE_LABEL
export SCENARIOS
export NUM_ENVS
export EVAL_STEPS
export ROUNDS
export FORCE_EVAL
export SUITE_ROOT

# Exp. 1 必须使用原始 VelHist task，不使用 MultiDynamic task。
export TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0}"
export MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_lstm_vel_token}"

# Exp. 1 使用原始严格道路约束，不启用 multi-dynamic no-offroad setting。
export SUCCESS_IGNORE_OUT_OF_ROAD="${SUCCESS_IGNORE_OUT_OF_ROAD:-0}"
export HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION="${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION:-0}"
export HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD="${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD:-0}"
export SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M="${SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M:-0.0}"
export MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M="${MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M:-0.0}"

echo "============================================================"
echo "[Exp1] Main Dynamic Avoidance"
echo "EXP1_MODE=$EXP1_MODE"
echo "TASK=$TASK"
echo "MODEL_TYPE=$MODEL_TYPE"
echo "MODEL_LABELS=$MODEL_LABELS"
echo "BASELINE_LABEL=$BASELINE_LABEL"
echo "SCENARIOS=$SCENARIOS"
echo "NUM_ENVS=$NUM_ENVS"
echo "EVAL_STEPS=$EVAL_STEPS"
echo "ROUNDS=$ROUNDS"
echo "FORCE_EVAL=$FORCE_EVAL"
echo "SUITE_ROOT=$SUITE_ROOT"
echo "============================================================"

bash eval_checkpoint_suite.sh "$EXP1_MODE"

EXP1_SUITE="$SUITE_ROOT" "${HISAF_PY}" scripts/hisaf/summarize_exp1_main_dynamic_avoidance.py

echo "============================================================"
echo "[OK] Exp. 1 finished"
echo "Summary:"
echo "  outputs/exp1_main_dynamic_avoidance/exp1_summary_latest.md"
echo "  outputs/exp1_main_dynamic_avoidance/exp1_aggregate_key_metrics_latest.csv"
echo "Suite:"
echo "  $SUITE_ROOT"
echo "============================================================"
