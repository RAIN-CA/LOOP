#!/usr/bin/env bash
# v3消融批量训练: 默认 nosup3 nogoal3 (goalfree家族, 与full3唯一差异见各配置块)
# 全部与full3同配方: reward-v3 + 场景池(变速4/5+16) + 1024env + 10000iter + seed42
# 纪律: 归档只复制不删除; run目录用PREV/NEW差分识别; 已归档自动skip
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

MODELS="${MODELS:-nosup3 nogoal3}"
L="logs/skrl/hisaf_go2_avoidance_direct"
RV3="env.reward_collision_weight=80.0 env.reward_dynamic_danger_zone_weight=12.0 env.reward_near_danger_weight=16.0 env.reward_danger_progress_decay=0.2"
STATUS_OUT="outputs/paper_results/v3_ablation_batch_status.txt"
echo "===== v3消融批量 $(date) models=[$MODELS] =====" > "$STATUS_OUT"

common_env () {
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_PROBE_ROLLOUT 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_MODEL_TYPE="temporal_predictive_lstm_vel_token_goalfree"
  export HISAF_MODEL_ROLLOUT_MULTITOKEN=1
  export HISAF_BEV_SUP_WEIGHT=1.0 HISAF_BEV_SUP_STRIDE=5 HISAF_BEV_SUP_OCC_BETA=3.0
  export HISAF_ENABLED_SCENARIOS="1,2,3,4,5,6,7,8,15,16"
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
}

model_env () {
  case "$1" in
    nosup3)  export HISAF_BEV_SUP=0 ;;
    nogoal3) export HISAF_BEV_SUP=1
             export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=0 ;;
    *) echo "[ERR] 未知模型 $1"; return 1 ;;
  esac
}

arc_of () { case "$1" in nosup3) echo "outputs/paper_results/nosup_v3_seed42";; nogoal3) echo "outputs/paper_results/nogoal_v3_seed42";; esac; }

for m in $MODELS; do
  ARC="$(arc_of "$m")"
  if [ -f "$ARC/checkpoints/agent_320000_final.pt" ]; then
    echo "[SKIP] $m 已归档: $ARC" | tee -a "$STATUS_OUT"; continue
  fi
  echo "===== [$(date +%H:%M)] 训练 $m (~7h) =====" | tee -a "$STATUS_OUT"
  PREV=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  (
    common_env
    model_env "$m"
    "${HISAF_PY}" scripts/skrl/train_bevsup.py \
      --task "Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0" \
      --num_envs 1024 --max_iterations 10000 --seed 42 $RV3
  ) > "/tmp/v3_abl_${m}.log" 2>&1
  RC=$?
  NEW=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  echo "$m: exit=$RC run_dir=$NEW" | tee -a "$STATUS_OUT"
  if [ "$RC" -ne 0 ] || [ "$NEW" = "$PREV" ] || [ ! -f "${NEW%/}/checkpoints/agent_320000.pt" ]; then
    echo "[FAIL] $m 训练异常, 跳过归档 (log: /tmp/v3_abl_${m}.log)" | tee -a "$STATUS_OUT"
    continue
  fi
  RUN="${NEW%/}"
  mkdir -p "$ARC/checkpoints" "$ARC/params" "$ARC/metrics"
  for st in 64000 128000 224000 320000; do
    cp -f "$RUN/checkpoints/agent_${st}.pt" "$ARC/checkpoints/" 2>/dev/null || true
  done
  cp -f "$RUN/checkpoints/agent_320000.pt" "$ARC/checkpoints/agent_320000_final.pt"
  cp -f "$RUN/checkpoints/best_agent.pt" "$ARC/checkpoints/" 2>/dev/null || true
  cp -f "$RUN/params/"*.yaml "$ARC/params/" 2>/dev/null || true
  EV=$(ls -1 "$RUN"/events.out.tfevents.* "$RUN"/**/events.out.tfevents.* 2>/dev/null | head -1)
  [ -n "$EV" ] && cp -f "$EV" "$ARC/metrics/"
  echo "run_dir: $RUN" > "$ARC/metrics/run_dir.txt"
  echo "[OK] $m 归档 -> $ARC" | tee -a "$STATUS_OUT"
  grep -E "GoalFree|BEVSup|DISABLED|stock PPO" "/tmp/v3_abl_${m}.log" | head -5 >> "$STATUS_OUT"
done
echo "===== 批量完成 $(date) =====" | tee -a "$STATUS_OUT"
