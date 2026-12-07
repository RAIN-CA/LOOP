#!/usr/bin/env bash
set -euo pipefail

export HISAF_METRICS_ENABLE="${HISAF_METRICS_ENABLE:-0}"
export HISAF_METRICS_CSV="${HISAF_METRICS_CSV:-0}"
export HISAF_METRICS_INTERVAL_STEPS="${HISAF_METRICS_INTERVAL_STEPS:-200}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/scripts/hisaf/_hisaf_bootstrap.sh

# ============================================================
# HiSAF: unset configurable-model env vars that may leak from a prior
# ablation/eval shell and corrupt the default vel_token (full) model load.
# play.sh always validates the FULL vel_token model unless MODEL_TYPE is
# explicitly overridden on the same command line.
# ============================================================
# ============================================================
# HiSAF model selector by id (MODEL env var). Clears any leaked model
# env vars first, then sets the full config for the chosen model so a
# prior ablation/eval shell can never corrupt the load.
#   MODEL unset|0 -> full (vel_token, independent model file)
#   MODEL 1 -> ablation w/o velocity token       (configurable)
#   MODEL 2 -> ablation w/o future rollout        (configurable)
#   MODEL 3 -> ablation w/o goal cross-attn        (configurable)
#   MODEL 4 -> ablation w/o velocity & rollout     (configurable)
# The ablation checkpoint is auto-selected from its v2_seed42 run unless
# CHECKPOINT/CKPT is set explicitly.
# ============================================================
unset HISAF_MODEL_FUTURE_STEPS HISAF_MODEL_USE_FUTURE_ROLLOUT \
      HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION \
      HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_MODEL_USE_TIME_EMBEDDING \
      HISAF_MODEL_USE_TRANSFORMER_DECODER
_MODEL_ID="${MODEL:-0}"
_abl_ckpt () {
  ls -1dt logs/skrl/hisaf_go2_avoidance_direct/*ablation_"$1"_v2_seed42*/ 2>/dev/null | head -1
}
case "$_MODEL_ID" in
  0|full|FULL|"")
    export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token
    ;;
  1)
    export HISAF_MODEL_TYPE=configurable
    export HISAF_MODEL_FUTURE_STEPS=5 HISAF_MODEL_USE_FUTURE_ROLLOUT=1
    export HISAF_MODEL_USE_VELOCITY_TOKEN=0 HISAF_MODEL_VELOCITY_FUSION=none
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
    [ -z "${CHECKPOINT:-}${CKPT:-}${HISAF_CHECKPOINT:-}" ] && CHECKPOINT="$(_abl_ckpt no_velocity_token)/checkpoints/best_agent.pt"
    echo "[HiSAF] MODEL=1 -> ablation w/o velocity token"
    ;;
  2)
    export HISAF_MODEL_TYPE=configurable
    export HISAF_MODEL_FUTURE_STEPS=0 HISAF_MODEL_USE_FUTURE_ROLLOUT=0
    export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
    [ -z "${CHECKPOINT:-}${CKPT:-}${HISAF_CHECKPOINT:-}" ] && CHECKPOINT="$(_abl_ckpt no_future_rollout)/checkpoints/best_agent.pt"
    echo "[HiSAF] MODEL=2 -> ablation w/o future rollout"
    ;;
  3)
    export HISAF_MODEL_TYPE=configurable
    export HISAF_MODEL_FUTURE_STEPS=5 HISAF_MODEL_USE_FUTURE_ROLLOUT=1
    export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=0
    [ -z "${CHECKPOINT:-}${CKPT:-}${HISAF_CHECKPOINT:-}" ] && CHECKPOINT="$(_abl_ckpt no_goal_cross_attn_decoder)/checkpoints/best_agent.pt"
    echo "[HiSAF] MODEL=3 -> ablation w/o goal cross-attn"
    ;;
  4)
    export HISAF_MODEL_TYPE=configurable
    export HISAF_MODEL_FUTURE_STEPS=0 HISAF_MODEL_USE_FUTURE_ROLLOUT=0
    export HISAF_MODEL_USE_VELOCITY_TOKEN=0 HISAF_MODEL_VELOCITY_FUSION=none
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
    [ -z "${CHECKPOINT:-}${CKPT:-}${HISAF_CHECKPOINT:-}" ] && CHECKPOINT="$(_abl_ckpt no_velocity_token_no_future_rollout)/checkpoints/best_agent.pt"
    echo "[HiSAF] MODEL=4 -> ablation w/o velocity & rollout"
    ;;
  *)
    echo "[HiSAF][ERROR] Unknown MODEL id: $_MODEL_ID (use 0=full,1,2,3,4)"; exit 1
    ;;
esac

if [ -n "${EXPERIMENT_CONFIG:-}" ]; then
  eval "$("${HISAF_PY}" scripts/hisaf/export_experiment_config.py "$EXPERIMENT_CONFIG" play)"
  export HISAF_EXPERIMENT_CONFIG_LOADED_PLAY=1
fi


# ============================================================
# HiSAF play validation entry
# ============================================================
# Fast usage:
#   bash play.sh                 # gui, default scenario 9, 4 envs
#   bash play.sh 9               # gui, scenario 9, 4 envs
#   bash play.sh 9 4             # gui, scenario 9, 4 envs
#   bash play.sh 9 4 test        # headless, scenario 9, 4 envs
#   bash play.sh 9 4 gui 5000    # gui, scenario 9, 4 envs, 5000 steps
#
# Optional wrapper:
#   ./play 9 4
#
# Positional arguments:
#   $1 = scenario id, direct env.force_scenario value
#   $2 = num_envs
#   $3 = mode: gui | test | headless
#   $4 = max_steps
#
# Environment overrides still work:
#   CHECKPOINT=/path/to/best_agent.pt bash play.sh 9 4
#   TASK=Isaac-... bash play.sh 9 4
# ============================================================

ARG1="${1:-}"
ARG2="${2:-}"
ARG3="${3:-}"
ARG4="${4:-}"

DEFAULT_SCENARIO="${SCENARIO:-3}"
DEFAULT_NUM_ENVS="${NUM_ENVS:-4}"
MODE="gui"

is_uint() {
  [[ "${1:-}" =~ ^[0-9]+$ ]]
}

normalize_mode() {
  case "${1:-gui}" in
    test|headless|h|smoke)
      echo "test"
      ;;
    gui|vis|visual|v|"")
      echo "gui"
      ;;
    *)
      echo "__invalid__"
      ;;
  esac
}

SCENARIO="$DEFAULT_SCENARIO"
NUM_ENVS="$DEFAULT_NUM_ENVS"

if [ -n "$ARG1" ]; then
  case "$ARG1" in
    test|headless|h|smoke|gui|vis|visual|v)
      MODE="$(normalize_mode "$ARG1")"
      ;;
    *)
      if is_uint "$ARG1"; then
        SCENARIO="$ARG1"
      else
        echo "[HiSAF][ERROR] Invalid scenario argument: $ARG1"
        echo "Usage: bash play.sh [scenario] [num_envs] [gui|test] [max_steps]"
        exit 1
      fi
      ;;
  esac
fi

if [ -n "$ARG2" ]; then
  case "$ARG2" in
    test|headless|h|smoke|gui|vis|visual|v)
      MODE="$(normalize_mode "$ARG2")"
      ;;
    *)
      if is_uint "$ARG2"; then
        NUM_ENVS="$ARG2"
      else
        echo "[HiSAF][ERROR] Invalid num_envs or mode argument: $ARG2"
        echo "Usage: bash play.sh [scenario] [num_envs] [gui|test] [max_steps]"
        exit 1
      fi
      ;;
  esac
fi

if [ -n "$ARG3" ]; then
  if is_uint "$ARG3"; then
    MAX_STEPS="$ARG3"
  else
    MODE="$(normalize_mode "$ARG3")"
    if [ "$MODE" = "__invalid__" ]; then
      echo "[HiSAF][ERROR] Invalid mode argument: $ARG3"
      echo "Use: gui or test/headless"
      exit 1
    fi
  fi
fi

if [ -n "$ARG4" ]; then
  if is_uint "$ARG4"; then
    MAX_STEPS="$ARG4"
  else
    echo "[HiSAF][ERROR] Invalid max_steps argument: $ARG4"
    echo "Usage: bash play.sh [scenario] [num_envs] [gui|test] [max_steps]"
    exit 1
  fi
fi

# ============================================================
# HiSAF: auto-map scenario id -> dedicated task (with force_scenario,
# obstacle speed, distractor baked in). Only applied when TASK is not
# explicitly set, so an explicit TASK=... still overrides.
#   16 -> Scn16 diagonal-random OOD
#   17 -> Scn17 head-on-random OOD
# All other scenarios fall back to the default DangerActiveStable task.
# ============================================================
if [ -z "${TASK:-}" ]; then
  case "$SCENARIO" in
    16) TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandom-Direct-v0" ;;
    17) TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandom-Direct-v0" ;;
  esac
fi
TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0}"


if [ "$MODE" = "test" ]; then
  export HEADLESS="${HEADLESS:-1}"
  MAX_STEPS="${MAX_STEPS:-1200}"
else
  export HEADLESS="${HEADLESS:-0}"
  MAX_STEPS="${MAX_STEPS:-3000}"
fi

# ---- checkpoint slot selector (env var CKPT) --------------------------------
# stable + OBSERVATION NORMALIZATION (RunningStandardScaler), seed42, 10000 iter.
# FULLY STABLE: no collapse anywhere, late-iter success 0.87-0.91 (std 0.008),
# collision ~0.009. Normalization was the missing piece that fixed all instability.
# 32x32 -> HISAF_MODEL_GRID_SIZE=32.
#   CKPT unset|best|0 -> best_agent.pt
#   1 -> agent_320000 (10000it/last, succ0.906)  2 -> agent_288000 (9000it)
#   3 -> agent_256000 (8000it)  4 -> agent_224000 (7000it)
export HISAF_MODEL_GRID_SIZE="${HISAF_MODEL_GRID_SIZE:-32}"
_slot_run="${CKPT_RUN:-logs/skrl/hisaf_go2_avoidance_direct/2026-08-15_21-48-43_ppo_torch_velhist_stable_normalized_seed42/}"
DEFAULT_CKPT="${_slot_run}checkpoints/best_agent.pt"
if [ -n "${CKPT:-}" ]; then
  case "$CKPT" in
    best|0|BEST) DEFAULT_CKPT="${_slot_run}checkpoints/best_agent.pt" ;;
    1)           DEFAULT_CKPT="${_slot_run}checkpoints/agent_320000.pt" ;;
    2)           DEFAULT_CKPT="${_slot_run}checkpoints/agent_288000.pt" ;;
    3)           DEFAULT_CKPT="${_slot_run}checkpoints/agent_256000.pt" ;;
    4)           DEFAULT_CKPT="${_slot_run}checkpoints/agent_224000.pt" ;;
    /*)          DEFAULT_CKPT="$CKPT" ;;
    *[!0-9]*)    DEFAULT_CKPT="${_slot_run}checkpoints/${CKPT}" ;;
    *)           DEFAULT_CKPT="${_slot_run}checkpoints/agent_$((CKPT*32)).pt" ;;
  esac
  echo "[HiSAF] CKPT slot='$CKPT' -> $DEFAULT_CKPT"
fi
# ----------------------------------------------------------------------------

CHECKPOINT="${HISAF_CHECKPOINT:-${CHECKPOINT:-$DEFAULT_CKPT}}"

# IsaacLab requires HEADLESS as 0/1. (3.0: headless is the default; GUI = --viz kit, no --headless flag.)
case "${HEADLESS}" in
  1|true|TRUE|yes|YES|on|ON)
    export HEADLESS=1
    HEADLESS_ARGS=()
    ;;
  0|false|FALSE|no|NO|off|OFF|"")
    export HEADLESS=0
    HEADLESS_ARGS=(--viz kit)   # Isaac Lab 3.0: the viewport must be requested explicitly
    ;;
  *)
    echo "[HiSAF][WARN] Unknown HEADLESS=${HEADLESS}; normalizing to 0"
    export HEADLESS=0
    HEADLESS_ARGS=(--viz kit)
    ;;
esac

if [ ! -f "$CHECKPOINT" ] && [ "${HISAF_SKIP_CHECKPOINT_LOAD:-0}" != "1" ]; then
  echo "[HiSAF][ERROR] checkpoint not found:"
  echo "  $CHECKPOINT"
  echo
  echo "Recent checkpoints:"
  find logs/skrl/hisaf_go2_avoidance_direct -path "*/checkpoints/*.pt" -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 20 \
    | cut -d' ' -f2-
  exit 1
fi

# High-level policy model.
export HISAF_MODEL_TYPE="${HISAF_MODEL_TYPE:-temporal_predictive_lstm_vel_token}"
export MODEL_TYPE="$HISAF_MODEL_TYPE"
export HISAF_CHECKPOINT="$CHECKPOINT"
export HISAF_YAW_CONTROL_MODE="${HISAF_YAW_CONTROL_MODE:-goal_heading}"

# Play length.
export HISAF_PLAY_MAX_STEPS="$MAX_STEPS"

# Official low-level Go2 locomotion bridge.
export HISAF_STRICT_LOCO_LOAD="${HISAF_STRICT_LOCO_LOAD:-1}"
export HISAF_DIRECT_LOCO_CLAMP_ACTION="${HISAF_DIRECT_LOCO_CLAMP_ACTION:-0}"

# Real policy validation by default.
export HISAF_SKIP_CHECKPOINT_LOAD="${HISAF_SKIP_CHECKPOINT_LOAD:-0}"
export HISAF_DEBUG_POLICY_COMMAND="${HISAF_DEBUG_POLICY_COMMAND:-0}"

# Clean visual validation by default.
export HISAF_LOCO_DEBUG="${HISAF_LOCO_DEBUG:-0}"
export HISAF_LOCO_OBS_DEBUG="${HISAF_LOCO_OBS_DEBUG:-0}"

# Safe eval is optional and off by default.
export HISAF_SAFE_EVAL_COMMAND="${HISAF_SAFE_EVAL_COMMAND:-0}"
export HISAF_SAFE_EVAL_MAX_VX="${HISAF_SAFE_EVAL_MAX_VX:-2.0}"
export HISAF_SAFE_EVAL_MAX_VY="${HISAF_SAFE_EVAL_MAX_VY:-0.6}"
export HISAF_SAFE_EVAL_MAX_WZ="${HISAF_SAFE_EVAL_MAX_WZ:-0.5}"

mkdir -p tmp/eval_logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="tmp/eval_logs/play_scene${SCENARIO}_scenario${SCENARIO}_${NUM_ENVS}env_${MAX_STEPS}steps_headless${HEADLESS}_${STAMP}.log"

echo "============================================================"
echo "[HiSAF] play.sh validation"
echo "============================================================"
echo "MODE=$MODE"
echo "SCENARIO=$SCENARIO"
echo "SCENARIO=$SCENARIO"
echo "TASK=$TASK"
echo "NUM_ENVS=$NUM_ENVS"
echo "MAX_STEPS=$MAX_STEPS"
echo "HEADLESS=$HEADLESS"
echo "HISAF_MODEL_TYPE=$HISAF_MODEL_TYPE"
echo "HISAF_YAW_CONTROL_MODE=$HISAF_YAW_CONTROL_MODE"
echo "CHECKPOINT=$CHECKPOINT"
echo "HISAF_SAFE_EVAL_COMMAND=$HISAF_SAFE_EVAL_COMMAND"
echo "LOG=$LOG"
echo "============================================================"

exec "${HISAF_PY}" scripts/skrl/play.py \
  --task "$TASK" \
  --num_envs "$NUM_ENVS" \
  --checkpoint "$CHECKPOINT" \
  "${HEADLESS_ARGS[@]}" \
  env.force_scenario="$SCENARIO" \
  2>&1 | tee "$LOG"
