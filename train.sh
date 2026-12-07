#!/usr/bin/env bash
set -euo pipefail

export HISAF_METRICS_ENABLE="${HISAF_METRICS_ENABLE:-1}"
export HISAF_METRICS_CSV="${HISAF_METRICS_CSV:-1}"
export HISAF_METRICS_INTERVAL_STEPS="${HISAF_METRICS_INTERVAL_STEPS:-200}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/scripts/hisaf/_hisaf_bootstrap.sh
mkdir -p tmp/stage_training_logs

if [ -n "${EXPERIMENT_CONFIG:-}" ]; then
  eval "$("${HISAF_PY}" scripts/hisaf/export_experiment_config.py "$EXPERIMENT_CONFIG" train)"
  export HISAF_EXPERIMENT_CONFIG_LOADED_TRAIN=1
fi


MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_lstm_vel_token}"
NUM_ENVS="${NUM_ENVS:-1024}"
TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0}"
REWARD_PROFILE="${HISAF_REWARD_PROFILE:-${REWARD_PROFILE:-basic_abs}}"
export HISAF_REWARD_PROFILE="${REWARD_PROFILE}"
export REWARD_PROFILE="${REWARD_PROFILE}"

# Compatibility aliases:
#   MAX_ITERATIONS applies to Stage A for single-stage smoke/full training.
#   HISAF_EXPERIMENT_SUFFIX applies to Stage A suffix.
#
# Prefer explicit STAGE_A_ITERS / STAGE_A_SUFFIX for curriculum runs.
STAGE_A_ITERS="${STAGE_A_ITERS:-${MAX_ITERATIONS:-4000}}"
STAGE_B_ITERS="${STAGE_B_ITERS:-4000}"

STAGE_A_SCENARIOS="${STAGE_A_SCENARIOS:-${HISAF_ENABLED_SCENARIOS:-1,2,3,4,5,6,7,8}}"
STAGE_B_SCENARIOS="${STAGE_B_SCENARIOS:-${HISAF_ENABLED_SCENARIOS:-1,2,3,4,5,6,7,8}}"

STAGE_A_SUFFIX="${STAGE_A_SUFFIX:-${HISAF_EXPERIMENT_SUFFIX:-final_veltoken_stage_a}}"
STAGE_B_SUFFIX="${STAGE_B_SUFFIX:-stageB_dynamic_goaldrive_gated_ep18_roadedge_recovery_sdf_diravoid_metrics_goal05_from_stageA}"

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
STAGE_A_LOG="tmp/stage_training_logs/${STAGE_A_SUFFIX}_${STAGE_A_ITERS}iter_${NUM_ENVS}env_${RUN_STAMP}.log"
STAGE_B_LOG="tmp/stage_training_logs/${STAGE_B_SUFFIX}_${STAGE_B_ITERS}iter_${NUM_ENVS}env_${RUN_STAMP}.log"

find_latest_stage_run() {
  local suffix="$1"

  find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 1 \
    -type d \
    -name "*_ppo_torch_${suffix}" \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-
}

print_header() {
  local title="$1"
  echo "============================================================"
  echo "${title}"
  echo "TIME=$(date --iso-8601=seconds)"
  echo "HISAF_ROOT=${HISAF_ROOT}"
  echo "ISAACLAB_ROOT=${ISAACLAB_ROOT}"
  echo "MODEL_TYPE=${MODEL_TYPE}"
  echo "NUM_ENVS=${NUM_ENVS}"
  echo "TASK=${TASK}"
  echo "REWARD_PROFILE=${REWARD_PROFILE}"
  echo "HISAF_ENABLED_SCENARIOS=${HISAF_ENABLED_SCENARIOS:-<unset>}"
  echo "STAGE_A_ITERS=${STAGE_A_ITERS}"
  echo "STAGE_B_ITERS=${STAGE_B_ITERS}"
  echo "STAGE_A_SCENARIOS=${STAGE_A_SCENARIOS}"
  echo "STAGE_B_SCENARIOS=${STAGE_B_SCENARIOS}"
  echo "STAGE_A_SUFFIX=${STAGE_A_SUFFIX}"
  echo "STAGE_B_SUFFIX=${STAGE_B_SUFFIX}"
  echo "HISAF_YAW_CONTROL_MODE=${HISAF_YAW_CONTROL_MODE:-goal_heading}"
  echo "============================================================"
}

run_stage_a() {
  print_header "[HiSAF] Stage A: static curriculum"
  echo "LOG=${STAGE_A_LOG}"

  HISAF_USE_TRANSFORMER_MODEL=1 \
  HISAF_MODEL_TYPE="${MODEL_TYPE}" \
  HISAF_REWARD_PROFILE="${REWARD_PROFILE}" \
  REWARD_PROFILE="${REWARD_PROFILE}" \
  HISAF_YAW_CONTROL_MODE="${HISAF_YAW_CONTROL_MODE:-goal_heading}" \
  HISAF_ENABLED_SCENARIOS="${STAGE_A_SCENARIOS}" \
  HISAF_EXPERIMENT_SUFFIX="${STAGE_A_SUFFIX}" \
  HISAF_SKRL_DEBUG_NONE=1 \
  "${HISAF_PY}" scripts/skrl/train.py \
    --task "${TASK}" \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${STAGE_A_ITERS}" \
    ${SEED:+--seed ${SEED}} \
    2>&1 | tee "${STAGE_A_LOG}"
}

get_stage_a_best_ckpt() {
  local stage_a_run
  stage_a_run="$(find_latest_stage_run "${STAGE_A_SUFFIX}")"

  if [ -z "${stage_a_run:-}" ] || [ ! -d "${stage_a_run}" ]; then
    echo "[ERROR] Could not find Stage A run directory for suffix=${STAGE_A_SUFFIX}" >&2
    exit 1
  fi

  local ckpt="${stage_a_run}/checkpoints/best_agent.pt"

  if [ ! -f "${ckpt}" ]; then
    echo "[ERROR] Could not find Stage A best checkpoint:" >&2
    echo "${ckpt}" >&2
    echo "[INFO] Available checkpoints:" >&2
    find "${stage_a_run}/checkpoints" -maxdepth 1 -type f -name "*.pt" -printf "%f %p\n" 2>/dev/null | sort >&2 || true
    exit 1
  fi

  echo "${ckpt}"
}

run_stage_b() {
  local stage_a_ckpt="$1"

  print_header "[HiSAF] Stage B: dynamic crossing curriculum from Stage A best"
  echo "STAGE_A_CKPT=${stage_a_ckpt}"
  echo "LOG=${STAGE_B_LOG}"

  HISAF_USE_TRANSFORMER_MODEL=1 \
  HISAF_MODEL_TYPE="${MODEL_TYPE}" \
  HISAF_REWARD_PROFILE="${REWARD_PROFILE}" \
  REWARD_PROFILE="${REWARD_PROFILE}" \
  HISAF_YAW_CONTROL_MODE="${HISAF_YAW_CONTROL_MODE:-goal_heading}" \
  HISAF_ENABLED_SCENARIOS="${STAGE_B_SCENARIOS}" \
  HISAF_EXPERIMENT_SUFFIX="${STAGE_B_SUFFIX}" \
  HISAF_SKRL_DEBUG_NONE=1 \
  "${HISAF_PY}" scripts/skrl/train.py \
    --task "${TASK}" \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${STAGE_B_ITERS}" \
    --checkpoint "${stage_a_ckpt}" \
    2>&1 | tee "${STAGE_B_LOG}"
}

MODE="${1:-two_stage}"

case "${MODE}" in
  two_stage|all)
    run_stage_a
    STAGE_A_CKPT="$(get_stage_a_best_ckpt)"
    run_stage_b "${STAGE_A_CKPT}"
    ;;
  stage_a)
    run_stage_a
    ;;
  stage_b)
    STAGE_A_CKPT="${CHECKPOINT:-}"
    if [ -z "${STAGE_A_CKPT}" ]; then
      STAGE_A_CKPT="$(get_stage_a_best_ckpt)"
    fi
    if [ ! -f "${STAGE_A_CKPT}" ]; then
      echo "[ERROR] Stage B checkpoint does not exist: ${STAGE_A_CKPT}"
      exit 1
    fi
    run_stage_b "${STAGE_A_CKPT}"
    ;;
  *)
    echo "[ERROR] Unknown mode: ${MODE}"
    echo "Usage:"
    echo "  bash train.sh                 # run Stage A then Stage B"
    echo "  bash train.sh two_stage       # run Stage A then Stage B"
    echo "  bash train.sh stage_a         # run only Stage A"
    echo "  bash train.sh stage_b         # run only Stage B from latest Stage A best"
    echo
    echo "Optional env vars:"
    echo "  NUM_ENVS=1024"
    echo "  STAGE_A_ITERS=4000"
    echo "  STAGE_B_ITERS=4000"
    echo "  STAGE_A_SCENARIOS=0,1,2"
    echo "  STAGE_B_SCENARIOS=0,1,2,3"
    echo "  CHECKPOINT=/path/to/stageA/checkpoints/best_agent.pt bash train.sh stage_b"
    exit 1
    ;;
esac

STAGE_A_RUN="$(find_latest_stage_run "${STAGE_A_SUFFIX}" || true)"
STAGE_B_RUN="$(find_latest_stage_run "${STAGE_B_SUFFIX}" || true)"

echo "============================================================"

# Generate reward visualization plots from recorded RL metrics.
plot_reward_curves_for_run() {
  local run_dir="$1"
  if [ -n "${run_dir:-}" ] && [ -d "${run_dir}/metrics" ]; then
    "${HISAF_PY}" scripts/hisaf/plot_reward_training_curves.py --run-dir "${run_dir}" || true
  fi
}

plot_reward_curves_for_run "${STAGE_A_RUN:-}"
plot_reward_curves_for_run "${STAGE_B_RUN:-}"


echo "[HiSAF] Training finished"
echo "STAGE_A_LOG=${STAGE_A_LOG}"
echo "STAGE_B_LOG=${STAGE_B_LOG}"
echo "STAGE_A_RUN=${STAGE_A_RUN:-<none>}"
if [ -n "${STAGE_A_RUN:-}" ] && [ -f "${STAGE_A_RUN}/checkpoints/best_agent.pt" ]; then
  echo "STAGE_A_BEST=${STAGE_A_RUN}/checkpoints/best_agent.pt"
fi
echo "STAGE_B_RUN=${STAGE_B_RUN:-<none>}"
if [ -n "${STAGE_B_RUN:-}" ] && [ -f "${STAGE_B_RUN}/checkpoints/best_agent.pt" ]; then
  echo "STAGE_B_BEST=${STAGE_B_RUN}/checkpoints/best_agent.pt"
fi
echo "============================================================"
