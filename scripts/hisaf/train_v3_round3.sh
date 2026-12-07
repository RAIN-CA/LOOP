#!/usr/bin/env bash
# round3(V4版): 因子格 + 单因子基线 + 旗舰种子
# 队列默认: v4_nosup:42, v4_noroll:42, v4_full:43, v4_full:44
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
QUEUE="${QUEUE:-v4nosup:42 v4noroll:42 v4noattn:42 v4full:43 v4full:44}"
L="logs/skrl/hisaf_go2_avoidance_direct"
RV3="env.reward_collision_weight=80.0 env.reward_dynamic_danger_zone_weight=12.0 env.reward_near_danger_weight=16.0 env.reward_danger_progress_decay=0.2"
ST="outputs/paper_results/v3_round3_status.txt"
echo "===== round3 $(date) queue=[$QUEUE] =====" > "$ST"

common_env () {
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_PROBE_ROLLOUT 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_BEV_SUP_WEIGHT=1.0 HISAF_BEV_SUP_STRIDE=5 HISAF_BEV_SUP_OCC_BETA=3.0
  export HISAF_ENABLED_SCENARIOS="1,2,3,4,5,6,7,8,15,16"
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
}
model_env () {
  case "$1" in
    v4full)   export HISAF_MODEL_TYPE=v4_full    HISAF_BEV_SUP=1 ;;
    v4nosup)  export HISAF_MODEL_TYPE=v4_full    HISAF_BEV_SUP=0 ;;
    v4noroll) export HISAF_MODEL_TYPE=v4_noroll  HISAF_BEV_SUP=1 ;;
    v4noattn) export HISAF_MODEL_TYPE=v4_noattn  HISAF_BEV_SUP=1 ;;
    *) echo "[ERR] 未知模型 $1"; return 1 ;;
  esac
}
arc_of () { case "$1" in
  v4full)   echo "outputs/paper_results/v4_full_seed$2";;
  v4nosup)  echo "outputs/paper_results/v4_nosup_seed$2";;
  v4noroll) echo "outputs/paper_results/v4_noroll_seed$2";;
  v4noattn) echo "outputs/paper_results/v4_noattn_seed$2";;
esac; }

for pair in $QUEUE; do
  m="${pair%%:*}"; sd="${pair#*:}"
  ARC="$(arc_of "$m" "$sd")"
  [ -f "$ARC/checkpoints/agent_320000_final.pt" ] && { echo "[SKIP] $m seed$sd" | tee -a "$ST"; continue; }
  echo "===== [$(date +%H:%M)] $m seed$sd =====" | tee -a "$ST"
  PREV=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  ( common_env; model_env "$m"
    "${HISAF_PY}" scripts/skrl/train_bevsup.py \
      --task "Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0" \
      --num_envs 1024 --max_iterations 10000 --seed "$sd" $RV3
  ) > "/tmp/v3r3_${m}_s${sd}.log" 2>&1
  RC=$?
  NEW=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  echo "$m seed$sd: exit=$RC run=$NEW" | tee -a "$ST"
  if [ "$RC" -ne 0 ] || [ "$NEW" = "$PREV" ] || [ ! -f "${NEW%/}/checkpoints/agent_320000.pt" ]; then
    echo "[FAIL] $m seed$sd, 跳过归档 (log: /tmp/v3r3_${m}_s${sd}.log)" | tee -a "$ST"; continue
  fi
  RUN="${NEW%/}"
  mkdir -p "$ARC/checkpoints" "$ARC/metrics"
  cp -f "$RUN/checkpoints/agent_320000.pt" "$ARC/checkpoints/agent_320000_final.pt"
  cp -f "$RUN/checkpoints/best_agent.pt" "$ARC/checkpoints/" 2>/dev/null || true
  echo "run_dir: $RUN" > "$ARC/metrics/run_dir.txt"
  echo "[OK] $m seed$sd -> $ARC" | tee -a "$ST"
  grep -E "V4|GoalFree|BEVSup|stock" "/tmp/v3r3_${m}_s${sd}.log" | head -4 >> "$ST"
done
echo "===== round3 done $(date) =====" | tee -a "$ST"
