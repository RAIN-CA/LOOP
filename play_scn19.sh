#!/usr/bin/env bash
# ============================================================
# play scn19 (occluded single-sided diagonal crosser) with the V8 stack.
# Usage:
#   bash play_scn19.sh                       # GUI, full seed42, fence_y=1.75, 4 envs
#   MODEL=noroll bash play_scn19.sh          # w/o-rollout checkpoint
#   FENCE_Y=1.60 bash play_scn19.sh          # severe fence; FENCE_Y=0 disables (C0)
#   SYNC=1 AHEAD=1.0 bash play_scn19.sh     # synchronised task, fixed ahead
#   SEED_TRAIN=43 NUM_ENVS=8 STEPS=4000 bash play_scn19.sh
#   bash play_scn19.sh test                  # headless smoke (no GUI)
# ============================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source scripts/hisaf/_hisaf_bootstrap.sh
MODE="${1:-gui}"; NUM_ENVS="${NUM_ENVS:-4}"; STEPS="${STEPS:-2500}"
MODEL="${MODEL:-full}"; SEED_TRAIN="${SEED_TRAIN:-42}"
FENCE_Y="${FENCE_Y:-1.75}"; SPEED_MIN="${SPEED_MIN:-1.6}"; SPEED_MAX="${SPEED_MAX:-2.0}"
SYNC="${SYNC:-0}"; AHEAD="${AHEAD:-1.0}"
# ---- V8 env, mirrored from run_v8_matrix_x.sh set_v8_env ----
export PYTHONUNBUFFERED=1
unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK 2>/dev/null || true
unset HISAF_PROBE_ROLLOUT HISAF_VELPROBE HISAF_FIGURE_CAM HISAF_PROBE_PRED_FROM_TAIL 2>/dev/null || true
unset HISAF_V8_SCAN_CHECK HISAF_V8_DUMP_DIR HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
export HISAF_YAW_CONTROL_MODE=goal_heading HISAF_V5_DETACH_ROLLOUT=0
export HISAF_V6_TOKEN_SOURCE=learned HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
export HISAF_ROLLOUT_INTERVAL_STEPS=10 HISAF_V61_FLOW_GRID=16 HISAF_V61_MAX_DISP=2.5
export HISAF_BEV_XMIN=-4.0 HISAF_BEV_XMAX=4.0 HISAF_BEV_YMIN=-4.0 HISAF_BEV_YMAX=4.0
export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
case "$MODEL" in
  full)   export HISAF_MODEL_TYPE=v8_full;   CKPT="outputs/paper_results/v8_full_seed${SEED_TRAIN}/checkpoints/agent_320000_final.pt" ;;
  noroll) export HISAF_MODEL_TYPE=v8_noroll; CKPT="outputs/paper_results/v8_noroll_seed${SEED_TRAIN}/checkpoints/agent_320000_final.pt" ;;
  *) echo "[ERROR] MODEL=full|noroll"; exit 1 ;;
esac
export MODEL_TYPE="$HISAF_MODEL_TYPE"
[ -f "$CKPT" ] || { echo "[ERROR] checkpoint missing: $CKPT"; exit 1; }
export HISAF_OCC_FENCE_Y="$FENCE_Y" HISAF_DISTRACTOR_DEBUG=1 HISAF_EVAL_SCENARIO=19
if [ "$SYNC" = "1" ]; then
  TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn19OracleV8Sync-Direct-v0"
  export HISAF_SYNC_AHEAD_MIN="$AHEAD" HISAF_SYNC_AHEAD_MAX="$AHEAD" HISAF_SYNC_VERBOSE=1
else
  TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn19OracleV8-Direct-v0"
fi
case "$MODE" in test|headless|h) HL=();; *) HL=(--viz kit);; esac   # 3.0: GUI = --viz kit
echo "== play scn19: MODEL=$MODEL seed=$SEED_TRAIN fence_y=$FENCE_Y speed=[$SPEED_MIN,$SPEED_MAX] sync=$SYNC task=$TASK"
"${HISAF_PY}" scripts/skrl/eval_baseline.py \
  --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$CKPT" --steps "$STEPS" \
  --action_hold 1 --seed 42 --target_episodes 300 --output_json /tmp/scn19_play.json "${HL[@]}" \
  env.force_scenario=19 env.dynamic_obstacle_min_speed="$SPEED_MIN" env.dynamic_obstacle_max_speed="$SPEED_MAX" env.distractor_enabled=true
