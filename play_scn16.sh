#!/usr/bin/env bash
# ============================================================
# 临时启动脚本: 查看 full 模型在场景16(斜向随机)的表现
# ============================================================
# 用法:
#   bash play_scn16.sh              # GUI, full, 场景16, 4环境
#   bash play_scn16.sh 8            # GUI, full, 场景16, 8环境
#   MODEL=noroll bash play_scn16.sh # GUI, noroll, 场景16 (对比用)
#   bash play_scn16.sh 4 test       # headless(无GUI服务器用这个)
#   SCN=17 bash play_scn16.sh       # 改看场景17(head-on)
#   SPEED_MIN=1.2 SPEED_MAX=1.6 bash play_scn16.sh  # 改速度区间
# ============================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- 参数 ----
NUM_ENVS="${1:-4}"
MODE="${2:-gui}"
SCN="${SCN:-16}"
MODEL="${MODEL:-full}"
SPEED_MIN="${SPEED_MIN:-1.0}"
SPEED_MAX="${SPEED_MAX:-1.4}"
STEPS="${STEPS:-3000}"

# 参数1若不是数字(比如误写 test),纠正
if ! [[ "$NUM_ENVS" =~ ^[0-9]+$ ]]; then
  MODE="$NUM_ENVS"; NUM_ENVS=4
fi

# ---- 环境引导 ----
source scripts/hisaf/_hisaf_bootstrap.sh

# ---- 清掉泄漏的模型env(避免上次eval污染shell) ----
unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER 2>/dev/null || true

# ---- 模型选择: full / noroll ----
FULL_CKPT="outputs/paper_results/full_seed42/checkpoints/best_agent.pt"
NOROLL_RUN="$(ls -1dt logs/skrl/hisaf_go2_avoidance_direct/*no_future_rollout_v2_seed42*/ 2>/dev/null | head -1 || true)"

export HISAF_USE_TRANSFORMER_MODEL=1
export HISAF_MODEL_GRID_SIZE=32
export HISAF_YAW_CONTROL_MODE="goal_heading"

case "$MODEL" in
  noroll|2)
    if [ -z "$NOROLL_RUN" ]; then
      echo "[ERROR] 找不到 no_future_rollout_v2_seed42 run"; exit 1
    fi
    CKPT="${NOROLL_RUN}checkpoints/best_agent.pt"
    export HISAF_MODEL_TYPE="temporal_predictive_lstm_configurable"
    export HISAF_MODEL_USE_FUTURE_ROLLOUT=0
    export HISAF_MODEL_FUTURE_STEPS=0
    export HISAF_MODEL_USE_VELOCITY_TOKEN=1
    export HISAF_MODEL_VELOCITY_FUSION=add
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
    MODEL_DESC="noroll(configurable, rollout=0)"
    ;;
  full|0|"")
    CKPT="$FULL_CKPT"
    export HISAF_MODEL_TYPE="temporal_predictive_lstm_vel_token"
    export HISAF_MODEL_USE_FUTURE_ROLLOUT=1
    MODEL_DESC="full(vel_token, rollout=1)"
    ;;
  *)
    echo "[ERROR] 未知 MODEL=$MODEL (用 full 或 noroll)"; exit 1
    ;;
esac
export MODEL_TYPE="$HISAF_MODEL_TYPE"
export HISAF_CHECKPOINT="$CKPT"

if [ ! -f "$CKPT" ]; then
  echo "[ERROR] checkpoint 不存在: $CKPT"; exit 1
fi

# ---- loco bridge ----
export HISAF_STRICT_LOCO_LOAD=1
export HISAF_DIRECT_LOCO_CLAMP_ACTION=0
export HISAF_SKIP_CHECKPOINT_LOAD=0

# ---- play 显示 ----
export HISAF_PLAY_MAX_STEPS="$STEPS"
export HISAF_METRICS_ENABLE=1
export HISAF_METRICS_CSV=0

# ---- headless 判定 ----
case "$MODE" in
  test|headless|h|smoke) HEADLESS_ARGS=(); export HEADLESS=1 ;;
  *)                     HEADLESS_ARGS=(--viz kit);   export HEADLESS=0 ;;   # 3.0: GUI = --viz kit
esac

# ---- 场景->task 映射(16/17 有专用task,其余用stable) ----
case "$SCN" in
  16) TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandom-Direct-v0" ;;
  17) TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandom-Direct-v0" ;;
  *)  TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0" ;;
esac
TASK="${TASK_OVERRIDE:-$TASK}"

echo "============================================================"
echo "[HiSAF] play 场景${SCN} (斜向随机, distractor on)"
echo "  MODEL   = $MODEL_DESC"
echo "  CKPT    = $CKPT"
echo "  TASK    = $TASK"
echo "  ENVS    = $NUM_ENVS   STEPS=$STEPS   MODE=$MODE(headless=$HEADLESS)"
echo "  SPEED   = $SPEED_MIN ~ $SPEED_MAX"
echo "============================================================"

"${HISAF_PY}" scripts/skrl/play.py \
  --task "$TASK" \
  --num_envs "$NUM_ENVS" \
  --checkpoint "$CKPT" \
  "${HEADLESS_ARGS[@]}" \
  env.force_scenario="$SCN" \
  env.dynamic_obstacle_min_speed="$SPEED_MIN" \
  env.dynamic_obstacle_max_speed="$SPEED_MAX" \
  env.distractor_enabled=true
