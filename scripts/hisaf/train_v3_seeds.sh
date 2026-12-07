#!/usr/bin/env bash
# 头条对(full3/noroll3)补训种子: 默认 seeds 43 44, 共4棒~28h
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
SEEDS="${SEEDS:-43 44}"
MODELS="${MODELS:-full3 noroll3}"
L="logs/skrl/hisaf_go2_avoidance_direct"
RV3="env.reward_collision_weight=80.0 env.reward_dynamic_danger_zone_weight=12.0 env.reward_near_danger_weight=16.0 env.reward_danger_progress_decay=0.2"
ST="outputs/paper_results/v3_seeds_batch_status.txt"
echo "===== v3种子批量 $(date) models=[$MODELS] seeds=[$SEEDS] =====" > "$ST"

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
    full3)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token_goalfree
      export HISAF_MODEL_ROLLOUT_MULTITOKEN=1
      export HISAF_BEV_SUP=1 ;;
    noroll3)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_FUTURE_STEPS=0
      export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add
      export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
      export HISAF_BEV_SUP=1 ;;
  esac
}
arc_of () { case "$1" in full3) echo "outputs/paper_results/full_v3_seed$2";; noroll3) echo "outputs/paper_results/noroll_v3_seed$2";; esac; }

for sd in $SEEDS; do
  for m in $MODELS; do
    ARC="$(arc_of "$m" "$sd")"
    [ -f "$ARC/checkpoints/agent_320000_final.pt" ] && { echo "[SKIP] $m seed$sd 已归档" | tee -a "$ST"; continue; }
    echo "===== [$(date +%H:%M)] $m seed$sd =====" | tee -a "$ST"
    PREV=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
    ( common_env; model_env "$m"
      "${HISAF_PY}" scripts/skrl/train_bevsup.py \
        --task "Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0" \
        --num_envs 1024 --max_iterations 10000 --seed "$sd" $RV3
    ) > "/tmp/v3_${m}_seed${sd}.log" 2>&1
    RC=$?
    NEW=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
    echo "$m seed$sd: exit=$RC run=$NEW" | tee -a "$ST"
    if [ "$RC" -ne 0 ] || [ "$NEW" = "$PREV" ] || [ ! -f "${NEW%/}/checkpoints/agent_320000.pt" ]; then
      echo "[FAIL] $m seed$sd 异常, 跳过归档" | tee -a "$ST"; continue
    fi
    RUN="${NEW%/}"
    mkdir -p "$ARC/checkpoints" "$ARC/metrics"
    cp -f "$RUN/checkpoints/agent_320000.pt" "$ARC/checkpoints/agent_320000_final.pt"
    cp -f "$RUN/checkpoints/best_agent.pt" "$ARC/checkpoints/" 2>/dev/null || true
    echo "run_dir: $RUN" > "$ARC/metrics/run_dir.txt"
    echo "[OK] $m seed$sd 归档 -> $ARC" | tee -a "$ST"
  done
done
echo "===== 完成 $(date) =====" | tee -a "$ST"
