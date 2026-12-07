#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/scripts/hisaf/_hisaf_bootstrap.sh

MODE="${1:-high}"

case "$MODE" in
  smoke)
    NUM_ENVS="${NUM_ENVS:-64}"
    EVAL_STEPS="${EVAL_STEPS:-300}"
    ROUNDS="${ROUNDS:-1}"
    ;;
  quick)
    NUM_ENVS="${NUM_ENVS:-256}"
    EVAL_STEPS="${EVAL_STEPS:-500}"
    ROUNDS="${ROUNDS:-1}"
    ;;
  full)
    NUM_ENVS="${NUM_ENVS:-512}"
    EVAL_STEPS="${EVAL_STEPS:-1000}"
    ROUNDS="${ROUNDS:-3}"
    ;;
  high)
    NUM_ENVS="${NUM_ENVS:-2048}"
    EVAL_STEPS="${EVAL_STEPS:-1000}"
    ROUNDS="${ROUNDS:-5}"
    ;;
  help|-h|--help)
    "${HISAF_PY}" scripts/hisaf/cached_eval_suite.py --help
    exit 0
    ;;
  *)
    echo "[ERROR] unknown mode: $MODE"
    echo "Use: smoke, quick, full, high"
    exit 1
    ;;
esac

"${HISAF_PY}" scripts/hisaf/cached_eval_suite.py \
  --registry "${MODEL_REGISTRY:-configs/eval/stageb_model_registry.csv}" \
  --labels "${MODEL_LABELS:-final8000,stageB_flexible_x4}" \
  --baseline-label "${BASELINE_LABEL:-final8000}" \
  --task "${TASK:-Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0}" \
  --model-type "${MODEL_TYPE:-temporal_predictive_lstm_vel_token}" \
  --scenarios "${SCENARIOS:-1,2,3,4,5,6,7,8,9,10}" \
  --num-envs "${NUM_ENVS}" \
  --steps "${EVAL_STEPS}" \
  --action-hold "${ACTION_HOLD:-1}" \
  --rounds "${ROUNDS}" \
  --seed-base "${SEED_BASE:-42}" \
  --success-road-tolerance-m "${SUCCESS_ROAD_TOLERANCE_M:-0.0}" \
  --success-multi-dynamic-road-tolerance-m "${SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M:-0.0}" \
  --success-ignore-out-of-road "${SUCCESS_IGNORE_OUT_OF_ROAD:-0}" \
  --hard-road-tolerance-m "${HARD_ROAD_TOLERANCE_M:-0.0}" \
  --multi-dynamic-hard-road-tolerance-m "${MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M:-0.0}" \
  --multi-dynamic-ignore-out-of-road-termination "${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION:-0}" \
  --multi-dynamic-ignore-out-of-road-reward "${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD:-0}" \
  --record-root "${EVAL_RECORD_ROOT:-outputs/eval_records}" \
  ${SUITE_ROOT:+--suite-root "$SUITE_ROOT"} \
  ${FORCE_EVAL:+--force}
