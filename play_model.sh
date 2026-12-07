#!/usr/bin/env bash
# ============================================================
# 独立 play 脚本: 查看任意消融模型在场景16/17的实际行为(GUI)
# 用 FINAL checkpoint(iter320000), 和评估一致
# ============================================================
# 用法:
#   bash play_model.sh full          # full 在场景16
#   bash play_model.sh joint         # joint(去vel去rollout) 在场景16
#   bash play_model.sh nogoal        # 去goal cross-attn 在场景16
#   bash play_model.sh novel         # 去velocity token 在场景16
#   bash play_model.sh noroll        # 去future rollout 在场景16
#   bash play_model.sh full 17       # full 在场景17
#   bash play_model.sh joint 16 8    # joint 场景16 8环境
#   bash play_model.sh full 16 4 test  # headless(无GUI)
# 环境变量:
#   SPEED_MIN/SPEED_MAX  速度区间(默认1.0/1.4)
#   STEPS                最大步数(默认3000)
# ============================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL="${1:-full}"
SCN="${2:-16}"
NUM_ENVS="${3:-4}"
MODE="${4:-gui}"
SPEED_MIN="${SPEED_MIN:-1.0}"
SPEED_MAX="${SPEED_MAX:-1.4}"
STEPS="${STEPS:-3000}"

# ---- 环境引导 ----
source scripts/hisaf/_hisaf_bootstrap.sh

# ---- 清掉泄漏的 debug / model env var(关键: 防止上次eval污染) ----
unset HISAF_DISTRACTOR_DEEP_DEBUG HISAF_DISTRACTOR_DEBUG HISAF_DISTRACTOR_CENTER_TEST 2>/dev/null || true
unset HISAF_FORCE_OBSTACLE_LOCAL_X HISAF_FORCE_OBSTACLE_LOCAL_Y 2>/dev/null || true
unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER 2>/dev/null || true

# ---- run 路径(精确, FINAL checkpoint) ----
L="logs/skrl/hisaf_go2_avoidance_direct"
CKPT_full="outputs/paper_results/full_seed42/checkpoints/agent_320000_final.pt"
CKPT_novel="$L/2026-08-16_18-38-23_ppo_torch_ablation_no_velocity_token_v2_seed42/checkpoints/agent_320000.pt"
CKPT_noroll="$L/2026-08-17_04-26-15_ppo_torch_ablation_no_future_rollout_v2_seed42/checkpoints/agent_320000.pt"
CKPT_nogoal="$L/2026-08-18_05-22-40_ppo_torch_ablation_no_goal_cross_attn_decoder_v2_seed42/checkpoints/agent_320000.pt"
CKPT_joint="$L/2026-08-18_15-39-52_ppo_torch_ablation_no_velocity_token_no_future_rollout_v2_seed42/checkpoints/agent_320000.pt"

export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
export HISAF_YAW_CONTROL_MODE=goal_heading

# ---- 模型开关(和评估脚本 set_model_env 完全一致) ----
case "$MODEL" in
  full)
    CKPT="$CKPT_full"
    export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token
    export HISAF_MODEL_USE_FUTURE_ROLLOUT=1
    DESC="full (vel_token, rollout=1, veltok=1, goalattn=1)" ;;
  novel|no_velocity_token)
    CKPT="$CKPT_novel"
    export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
    export HISAF_MODEL_USE_FUTURE_ROLLOUT=1 HISAF_MODEL_FUTURE_STEPS=5
    export HISAF_MODEL_USE_VELOCITY_TOKEN=0
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
    DESC="no_velocity_token (rollout=1, veltok=0, goalattn=1)" ;;
  noroll|no_future_rollout)
    CKPT="$CKPT_noroll"
    export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
    export HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_FUTURE_STEPS=0
    export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
    DESC="no_future_rollout (rollout=0, veltok=1, goalattn=1)" ;;
  nogoal|no_goal_cross_attn_decoder)
    CKPT="$CKPT_nogoal"
    export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
    export HISAF_MODEL_USE_FUTURE_ROLLOUT=1 HISAF_MODEL_FUTURE_STEPS=5
    export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=0
    DESC="no_goal_cross_attn (rollout=1, veltok=1, goalattn=0)" ;;
  joint)
    CKPT="$CKPT_joint"
    export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
    export HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_FUTURE_STEPS=0
    export HISAF_MODEL_USE_VELOCITY_TOKEN=0
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
    DESC="joint (rollout=0, veltok=0, goalattn=1)" ;;
  *)
    echo "[ERROR] 未知模型: $MODEL"
    echo "  可选: full / novel / noroll / nogoal / joint"
    exit 1 ;;
esac
export MODEL_TYPE="$HISAF_MODEL_TYPE"

if [ ! -f "$CKPT" ]; then echo "[ERROR] checkpoint不存在: $CKPT"; exit 1; fi

# ---- loco bridge ----
export HISAF_STRICT_LOCO_LOAD=1
export HISAF_DIRECT_LOCO_CLAMP_ACTION=0
export HISAF_SKIP_CHECKPOINT_LOAD=0
export HISAF_PLAY_MAX_STEPS="$STEPS"
export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0

# ---- headless 判定 ----
case "$MODE" in
  test|headless|h|smoke) HEADLESS_ARGS=() ;;
  *)                     HEADLESS_ARGS=(--viz kit) ;;   # Isaac Lab 3.0: GUI = --viz kit
esac

# ---- 场景->task ----
case "$SCN" in
  16) TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandom-Direct-v0" ;;
  17) TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandom-Direct-v0" ;;
  *)  TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0" ;;
esac

echo "============================================================"
echo "[HiSAF] play 模型=$MODEL  场景=$SCN"
echo "  $DESC"
echo "  CKPT = $CKPT"
echo "  TASK = $TASK"
echo "  ENVS=$NUM_ENVS STEPS=$STEPS MODE=$MODE SPEED=$SPEED_MIN~$SPEED_MAX"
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
