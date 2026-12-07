# V7 训练链 (无shebang, 请用 bash 调用)
# 正式:  QUEUE="v7full:42" bash scripts/hisaf/train_v7_seed42.sh
# 冒烟:  MAXIT=20 ARCHIVE=0 bash scripts/hisaf/train_v7_seed42.sh
# 短跑:  MAXIT=2000 ARCHIVE=0 bash scripts/hisaf/train_v7_seed42.sh   (探针体检用)
#
# V7 相对 V6.1 只动感知前端与窗口几何,训练场景集刻意保持不变
# (1,2,3,4,5,6,7,8,15,16),scn17/18 仍是 OOD 测试场景 —— 这样矩阵里
# 唯一变化的自变量就是感知,归因才干净。
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
QUEUE="${QUEUE:-v7full:42}"
MAXIT="${MAXIT:-10000}"
ARCHIVE="${ARCHIVE:-1}"
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV7-Direct-v0"
L="logs/skrl/hisaf_go2_avoidance_direct"
RV3="env.reward_collision_weight=80.0 env.reward_dynamic_danger_zone_weight=12.0 env.reward_near_danger_weight=16.0 env.reward_danger_progress_decay=0.2"
ST="outputs/paper_results/v7_status.txt"
mkdir -p outputs/paper_results
echo "===== v7 $(date) queue=[$QUEUE] maxit=$MAXIT archive=$ARCHIVE =====" >> "$ST"

common_env () {
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_PROBE_ROLLOUT 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=48
  export HISAF_YAW_CONTROL_MODE=goal_heading
  # OCC_BETA 23: binary disc targets occupy ~1.7% of cells vs ~20% for the old
  # gaussian blobs, so beta=3 would leave the positive class only 8.8% of the
  # weighted gradient and let "predict all zeros" win. 23 restores the 29.7%
  # share the gaussian era had. Verify with the probe, not with the loss curve:
  # under a 98% negative target an all-zero collapse makes the LOSS look better.
  export HISAF_BEV_SUP_WEIGHT=1.0 HISAF_BEV_SUP_STRIDE=5 HISAF_BEV_SUP_OCC_BETA=23
  export HISAF_BEV_SUP_EGO_DECOUPLE=0
  export HISAF_BEV_SUP_ORACLE=1 HISAF_BEV_SUP_ORACLE_DIM=11520 HISAF_BEV_SUP_EXPECT_OBS=39209
  export HISAF_ROLLOUT_INTERVAL_STEPS=10
  export HISAF_V6_PROBE_SPEED=1.0 HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  export HISAF_BEV_XMIN=-3.5 HISAF_BEV_XMAX=3.5 HISAF_BEV_YMIN=-3.5 HISAF_BEV_YMAX=3.5
  export HISAF_V61_FLOW_GRID=16 HISAF_V61_MAX_DISP=4.5
  # probe surfaces cost ~377 MB of retained tensors at B=8192/48x48; eval turns
  # them back on by default. NOTE the future_frame attributes are NOT gated:
  # train_bevsup backprops the oracle loss through them.
  export HISAF_V61_EXPOSE=0
  export HISAF_ENABLED_SCENARIOS="1,2,3,4,5,6,7,8,15,16"
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
}
model_env () {
  case "$1" in
    v7full)   export HISAF_MODEL_TYPE=v7_full   HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=learned ;;
    v7norisk) export HISAF_MODEL_TYPE=v7_full   HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=zero ;;
    v7noroll) export HISAF_MODEL_TYPE=v7_noroll HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=learned ;;
    *) echo "[ERR] 未知模型 $1"; return 1 ;;
  esac
}
arc_of () { case "$1" in
  v7full)   echo "outputs/paper_results/v7_full_seed$2";;
  v7norisk) echo "outputs/paper_results/v7_norisk_seed$2";;
  v7noroll) echo "outputs/paper_results/v7_noroll_seed$2";;
esac; }

for pair in $QUEUE; do
  m="${pair%%:*}"; sd="${pair#*:}"
  ARC="$(arc_of "$m" "$sd")"
  if [ "$ARCHIVE" = "1" ] && [ -f "$ARC/checkpoints/agent_320000_final.pt" ]; then
    echo "[SKIP] $m seed$sd 已归档" | tee -a "$ST"; continue
  fi
  SUF="v7_${m#v7}_s${sd}"
  echo "===== [$(date +%H:%M)] $m seed$sd suffix=$SUF (agent yaml: skrl_ppo_v7_cfg.yaml, mini_batches=8) =====" | tee -a "$ST"
  PREV=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  ( common_env; model_env "$m"
    export HISAF_EXPERIMENT_SUFFIX="$SUF"
    "${HISAF_PY}" scripts/skrl/train_bevsup.py --task "$TASK" --num_envs 1024 --max_iterations "$MAXIT" --seed "$sd" $RV3
  ) > "/tmp/v7_${m}_s${sd}.log" 2>&1
  RC=$?
  NEW=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  echo "$m seed$sd: exit=$RC run=$NEW" | tee -a "$ST"
  if [ "$ARCHIVE" = "0" ]; then
    echo "[SMOKE] 不归档; 自检行:" | tee -a "$ST"
    grep -E "HiSAF..V7|HiSAF..V6|Oracle|BEVSup|obs_dim_expected|num_rays|RuntimeError|Error" "/tmp/v7_${m}_s${sd}.log" | head -20 | tee -a "$ST"
    if [ "$RC" -ne 0 ]; then
      echo "[SMOKE][FAIL] rc=$RC 尾部日志:" | tee -a "$ST"
      tail -40 "/tmp/v7_${m}_s${sd}.log" | tee -a "$ST"
    fi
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
  else
    echo "[FAIL] $m seed$sd rc=$RC newok=$NEWOK ckpt=$OKF" | tee -a "$ST"
    tail -25 "/tmp/v7_${m}_s${sd}.log" | tee -a "$ST"
  fi
done
echo "===== v7 队列结束 $(date) =====" | tee -a "$ST"
