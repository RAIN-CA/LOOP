#!/usr/bin/env bash
# ============================================================
# BEV监督goalfree模型专属play
# 用法: bash play_bevsup.sh <场景ID> <env数量>
#   例:  bash play_bevsup.sh 16 4     # 场景16, 4环境, GUI
#        bash play_bevsup.sh 3 8      # 场景3, 8环境
#   可选env: HEADLESS=1 无GUI | STEPS=5000 | SPEED_MIN/MAX 覆盖速度
#            RUN=<run目录> 换checkpoint
# ============================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCN="${1:?用法: bash play_bevsup.sh <场景ID> <env数量>}"
NUM_ENVS="${2:?用法: bash play_bevsup.sh <场景ID> <env数量>}"

source scripts/hisaf/_hisaf_bootstrap.sh

# 清泄漏env(探针/调试/模型开关/监督开关都与play无关)
unset HISAF_PROBE_ROLLOUT HISAF_BEV_SUP HISAF_BEV_SUP_WEIGHT HISAF_BEV_SUP_STRIDE 2>/dev/null || true
unset HISAF_DISTRACTOR_DEEP_DEBUG HISAF_DISTRACTOR_DEBUG HISAF_DISTRACTOR_CENTER_TEST 2>/dev/null || true
unset HISAF_FORCE_OBSTACLE_LOCAL_X HISAF_FORCE_OBSTACLE_LOCAL_Y 2>/dev/null || true
unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER 2>/dev/null || true

# goalfree模型配置
export HISAF_USE_TRANSFORMER_MODEL=1
export HISAF_MODEL_TYPE="temporal_predictive_lstm_vel_token_goalfree"
export MODEL_TYPE="$HISAF_MODEL_TYPE"
export HISAF_MODEL_GRID_SIZE=32
# NOGOAL=1 -> 评nogoal配置(goal-attn关); MULTITOKEN默认开(v3家族)
export HISAF_MODEL_ROLLOUT_MULTITOKEN="${MULTITOKEN:-1}"
[ "${NOGOAL:-0}" = "1" ] && export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=0
export HISAF_YAW_CONTROL_MODE=goal_heading
export HISAF_STRICT_LOCO_LOAD=1
export HISAF_DIRECT_LOCO_CLAMP_ACTION=0
export HISAF_SKIP_CHECKPOINT_LOAD=0
export HISAF_PLAY_MAX_STEPS="${STEPS:-3000}"
export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0

# checkpoint(默认: BEV监督训练run的final)
RUN="${RUN:-outputs/paper_results/full_bevsup_seed42}"
CKPT="$RUN/checkpoints/agent_320000_final.pt"
[ -f "$CKPT" ] || CKPT="$RUN/checkpoints/agent_320000.pt"
[ -f "$CKPT" ] || CKPT=$(ls -1t "$RUN/checkpoints/"agent_*.pt 2>/dev/null | grep -v best | head -1 || true)
[ -n "${CKPT:-}" ] && [ -f "$CKPT" ] || { echo "[ERROR] 找不到checkpoint于 $RUN/checkpoints/"; exit 1; }

# 场景->task(显式传训练速度0.30-1.20,避开Scn16/17类的1.6-1.8默认值)
case "$SCN" in
  16) TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandom-Direct-v0" ;;
  17) TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandom-Direct-v0" ;;
  18) TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandom-Direct-v0" ;;
  *)  TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0" ;;
esac

HEADLESS_ARGS=(--viz kit)   # Isaac Lab 3.0: GUI = --viz kit, headless = no flag
[ "${HEADLESS:-0}" = "1" ] && HEADLESS_ARGS=()

echo "============================================================"
echo "[HiSAF] play BEV监督goalfree模型  场景=$SCN  envs=$NUM_ENVS"
echo "  CKPT = $CKPT"
echo "  TASK = $TASK"
echo "  SPEED= ${SPEED_MIN:-0.30} ~ ${SPEED_MAX:-1.20}  STEPS=${STEPS:-3000}"
echo "============================================================"

"${HISAF_PY}" scripts/skrl/play_bevsup.py \
  --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$CKPT" \
  "${HEADLESS_ARGS[@]}" \
  env.force_scenario="$SCN" \
  env.dynamic_obstacle_min_speed="${SPEED_MIN:-0.30}" \
  env.dynamic_obstacle_max_speed="${SPEED_MAX:-1.20}" \
  env.distractor_enabled=true
