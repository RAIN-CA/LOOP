#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/scripts/hisaf/_hisaf_bootstrap.sh

CONFIG="${CONFIG:-configs/experiments/eval_multi_dynamic_final.yaml}"
if [ -f "$CONFIG" ]; then
  eval "$("${HISAF_PY}" scripts/hisaf/export_experiment_config.py "$CONFIG" play)"
fi

TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0}"

ARG1="${1:-9}"
ARG2="${2:-gui}"
ARG3="${3:-${NUM_ENVS:-4}}"
ARG4="${4:-}"

case "$ARG1" in
  list|help|-h|--help)
    cat <<'USAGE'
Usage:
  bash test_task.sh [scenario] [gui|test] [num_envs] [max_steps]

Examples:
  bash test_task.sh 9 gui 4 3000
  bash test_task.sh 9 test 4 300
  bash test_task.sh 10 gui 4 3000
  bash test_task.sh 10 test 8 500

Scenarios:
  9   two simultaneous crossing obstacles
  10  three simultaneous crossing obstacles

Environment overrides:
  TASK=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0
  CONFIG=configs/experiments/eval_multi_dynamic_final.yaml
  CHECKPOINT=/path/to/checkpoint.pt
USAGE
    exit 0
    ;;
esac

SCENARIO="$ARG1"
MODE="$ARG2"
NUM_ENVS="$ARG3"

case "$SCENARIO" in
  9|10) ;;
  *)
    echo "[HiSAF][ERROR] Unsupported scenario: $SCENARIO"
    echo "Use 9 or 10. Run: bash test_task.sh list"
    exit 1
    ;;
esac

case "$MODE" in
  test|headless|h|smoke)
    export HEADLESS=1
    MAX_STEPS="${ARG4:-${MAX_STEPS:-300}}"
    HEADLESS_ARGS=()
    ;;
  gui|vis|visual|v)
    export HEADLESS=0
    MAX_STEPS="${ARG4:-${MAX_STEPS:-3000}}"
    HEADLESS_ARGS=(--viz kit)   # Isaac Lab 3.0: viewport on request only
    ;;
  *)
    echo "[HiSAF][ERROR] Unknown mode: $MODE"
    echo "Use gui or test."
    exit 1
    ;;
esac

DEFAULT_CKPT="logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt"
CHECKPOINT="${HISAF_CHECKPOINT:-${CHECKPOINT:-$DEFAULT_CKPT}}"

if [ ! -f "$CHECKPOINT" ] && [ "${HISAF_SKIP_CHECKPOINT_LOAD:-0}" != "1" ]; then
  echo "[HiSAF][ERROR] checkpoint not found:"
  echo "  $CHECKPOINT"
  exit 1
fi

export HISAF_MODEL_TYPE="${HISAF_MODEL_TYPE:-temporal_predictive_lstm_vel_token}"
export MODEL_TYPE="$HISAF_MODEL_TYPE"
export HISAF_CHECKPOINT="$CHECKPOINT"
export HISAF_PLAY_MAX_STEPS="$MAX_STEPS"

export HISAF_STRICT_LOCO_LOAD="${HISAF_STRICT_LOCO_LOAD:-1}"
export HISAF_DIRECT_LOCO_CLAMP_ACTION="${HISAF_DIRECT_LOCO_CLAMP_ACTION:-0}"
export HISAF_SKIP_CHECKPOINT_LOAD="${HISAF_SKIP_CHECKPOINT_LOAD:-0}"
export HISAF_YAW_CONTROL_MODE="${HISAF_YAW_CONTROL_MODE:-goal_heading}"

mkdir -p tmp/test_task_logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/test_task_logs/task_multidynamic_scenario${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_headless${HEADLESS}_${STAMP}.log"

echo "============================================================"
echo "[HiSAF] test_task.sh"
echo "============================================================"
echo "TASK=$TASK"
echo "SCENARIO=$SCENARIO"
echo "MODE=$MODE"
echo "NUM_ENVS=$NUM_ENVS"
echo "MAX_STEPS=$MAX_STEPS"
echo "HEADLESS=$HEADLESS"
echo "CONFIG=$CONFIG"
echo "HISAF_MODEL_TYPE=$HISAF_MODEL_TYPE"
echo "CHECKPOINT=$CHECKPOINT"
echo "LOG=$LOG"
echo "============================================================"

exec "${HISAF_PY}" scripts/skrl/play.py \
  --task "$TASK" \
  --num_envs "$NUM_ENVS" \
  --checkpoint "$CHECKPOINT" \
  "${HEADLESS_ARGS[@]}" \
  env.force_scenario="$SCENARIO" \
  2>&1 | tee "$LOG"
