# V5 seed42 训练链 (无shebang, 请用 bash 调用)
# 正式:  bash scripts/hisaf/train_v5_seed42.sh            (QUEUE默认 v5full:42 v5noroll:42)
# 冒烟:  MAXIT=20 ARCHIVE=0 QUEUE="v5full:42" bash scripts/hisaf/train_v5_seed42.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
QUEUE="${QUEUE:-v5full:42 v5noroll:42}"
MAXIT="${MAXIT:-10000}"
ARCHIVE="${ARCHIVE:-1}"
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStablePose-Direct-v0"
L="logs/skrl/hisaf_go2_avoidance_direct"
RV3="env.reward_collision_weight=80.0 env.reward_dynamic_danger_zone_weight=12.0 env.reward_near_danger_weight=16.0 env.reward_danger_progress_decay=0.2"
ST="outputs/paper_results/v5_status.txt"
mkdir -p outputs/paper_results
echo "===== v5 $(date) queue=[$QUEUE] maxit=$MAXIT archive=$ARCHIVE =====" >> "$ST"

common_env () {
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_PROBE_ROLLOUT 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_BEV_SUP_WEIGHT=1.0 HISAF_BEV_SUP_STRIDE=5 HISAF_BEV_SUP_OCC_BETA=3.0
  export HISAF_BEV_SUP_EGO_DECOUPLE=1 HISAF_BEV_SUP_EXPECT_OBS=12329
  export HISAF_BEV_XMIN=-2.0 HISAF_BEV_XMAX=2.0 HISAF_BEV_YMIN=-2.0 HISAF_BEV_YMAX=2.0
  export HISAF_ENABLED_SCENARIOS="1,2,3,4,5,6,7,8,15,16"
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
}
model_env () {
  case "$1" in
    v5full)   export HISAF_MODEL_TYPE=v5_full   HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=0 ;;
    v5detach) export HISAF_MODEL_TYPE=v5_full   HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=1 ;;
    v5noroll) export HISAF_MODEL_TYPE=v5_noroll HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=0 ;;
    *) echo "[ERR] 未知模型 $1"; return 1 ;;
  esac
}
arc_of () { case "$1" in
  v5full)   echo "outputs/paper_results/v5_full_seed$2";;
  v5detach) echo "outputs/paper_results/v5_detach_seed$2";;
  v5noroll) echo "outputs/paper_results/v5_noroll_seed$2";;
esac; }

for pair in $QUEUE; do
  m="${pair%%:*}"; sd="${pair#*:}"
  ARC="$(arc_of "$m" "$sd")"
  if [ "$ARCHIVE" = "1" ] && [ -f "$ARC/checkpoints/agent_320000_final.pt" ]; then
    echo "[SKIP] $m seed$sd 已归档" | tee -a "$ST"; continue
  fi
  SUF="v5_${m#v5}_s${sd}"
  echo "===== [$(date +%H:%M)] $m seed$sd suffix=$SUF =====" | tee -a "$ST"
  PREV=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  ( common_env; model_env "$m"
    export HISAF_EXPERIMENT_SUFFIX="$SUF"
    "${HISAF_PY}" scripts/skrl/train_bevsup.py \
      --task "$TASK" \
      --num_envs 1024 --max_iterations "$MAXIT" --seed "$sd" $RV3
  ) > "/tmp/v5_${m}_s${sd}.log" 2>&1
  RC=$?
  NEW=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  echo "$m seed$sd: exit=$RC run=$NEW" | tee -a "$ST"
  if [ "$ARCHIVE" = "0" ]; then
    echo "[SMOKE] 不归档; 自检行:" | tee -a "$ST"
    grep -E "BEVSup|HiSAF..V5|HISAF_EXPERIMENT_SUFFIX|obs_dim_expected|ego_decouple|Observation space|RuntimeError|Error" "/tmp/v5_${m}_s${sd}.log" | head -14 | tee -a "$ST"
    continue
  fi
  OKF="${NEW%/}/checkpoints/agent_320000.pt"
  NEWOK=1; [ "$NEW" = "$PREV" ] && NEWOK=0
  if [ "$RC" -eq 0 ] && [ "$NEWOK" -eq 1 ] && [ -f "$OKF" ]; then
    RUN="${NEW%/}"
    mkdir -p "$ARC/checkpoints" "$ARC/metrics"
    cp -f "$RUN/checkpoints/agent_320000.pt" "$ARC/checkpoints/agent_320000_final.pt"
    cp -f "$RUN/checkpoints/best_agent.pt" "$ARC/checkpoints/" 2>/dev/null || true
    echo "run_dir: $RUN" > "$ARC/metrics/run_dir.txt"
    echo "[OK] $m seed$sd -> $ARC" | tee -a "$ST"
    grep -E "HiSAF..V5|BEVSup" "/tmp/v5_${m}_s${sd}.log" | head -4 >> "$ST"
  else
    echo "[FAIL] $m seed$sd, 跳过归档 (log: /tmp/v5_${m}_s${sd}.log)" | tee -a "$ST"
  fi
done
echo "===== v5 done $(date) =====" | tee -a "$ST"
