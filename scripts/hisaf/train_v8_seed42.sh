# V8 训练链 (无shebang, 请用 bash 调用; 训练统一在 tmux train 窗口点火)
# 正式:  bash scripts/hisaf/train_v8_seed42.sh                      (QUEUE默认 v8full:42)
# 消融:  QUEUE="v8godview:42" bash scripts/hisaf/train_v8_seed42.sh   (同窗口/同distractor带, 旧解析高斯前端)
# 冒烟:  MAXIT=20 ARCHIVE=0 bash scripts/hisaf/train_v8_seed42.sh
#
# V8 = V6.1 模型 + 激光点云 float BEV + +-4m 窗口(32x32) + distractor 带 |y| 2.1..3.3。
# 训练场景集与 V6/V6.1 完全一致 (1,2,3,4,5,6,7,8,15,16), scn17/18 仍是 OOD 测试。
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
QUEUE="${QUEUE:-v8full:42}"
MAXIT="${MAXIT:-10000}"
ARCHIVE="${ARCHIVE:-1}"
NUM_ENVS="${NUM_ENVS:-1024}"
OCC_BETA="${OCC_BETA:-3.0}"
L="logs/skrl/hisaf_go2_avoidance_direct"
RV3="env.reward_collision_weight=80.0 env.reward_dynamic_danger_zone_weight=12.0 env.reward_near_danger_weight=16.0 env.reward_danger_progress_decay=0.2"
ST="outputs/paper_results/v8_status.txt"
mkdir -p outputs/paper_results
echo "===== v8 $(date) queue=[$QUEUE] maxit=$MAXIT archive=$ARCHIVE occ_beta=$OCC_BETA =====" >> "$ST"

common_env () {
  export PYTHONUNBUFFERED=1
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_PROBE_ROLLOUT 2>/dev/null || true
  unset HISAF_V8_SCAN_CHECK HISAF_V8_DUMP_DIR 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  # OCC_BETA 3.0 = V6.1 value. Measured on the V8 task (check_v8_scan, 16 env x 200
  # steps, training scenario mix): C_t cells>0 = 18.8%, i.e. the same positive-class
  # density as the V6.1 +-2 m god-view (~20%), because the wider window also brings
  # the |y| 2.1..3.3 distractor band into view. Override with OCC_BETA=... if needed.
  export HISAF_BEV_SUP_WEIGHT=1.0 HISAF_BEV_SUP_STRIDE=5 HISAF_BEV_SUP_OCC_BETA="$OCC_BETA"
  export HISAF_BEV_SUP_EGO_DECOUPLE=0
  export HISAF_BEV_SUP_ORACLE=1 HISAF_BEV_SUP_ORACLE_DIM=5120 HISAF_BEV_SUP_EXPECT_OBS=17449
  export HISAF_ROLLOUT_INTERVAL_STEPS=10
  export HISAF_V6_PROBE_SPEED=1.0 HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  # V8 geometry: +-4 m window, 16x16 flow field (0.5 m cells, same physical
  # granularity as V6.1's 8x8 over +-2 m), max_disp 2.5 m (targets are in the
  # current robot frame -> only obstacle displacement, <= 2 m/s * 1 s).
  export HISAF_BEV_XMIN=-4.0 HISAF_BEV_XMAX=4.0 HISAF_BEV_YMIN=-4.0 HISAF_BEV_YMAX=4.0
  export HISAF_V61_FLOW_GRID=16 HISAF_V61_MAX_DISP=2.5
  export HISAF_V61_EXPOSE=0
  export HISAF_ENABLED_SCENARIOS="1,2,3,4,5,6,7,8,15,16"
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
}
model_env () {
  case "$1" in
    v8full)    export HISAF_MODEL_TYPE=v8_full   HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=learned ;;
    v8godview) export HISAF_MODEL_TYPE=v8_full   HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=learned ;;
    v8norisk)  export HISAF_MODEL_TYPE=v8_full   HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=zero ;;
    v8noroll)  export HISAF_MODEL_TYPE=v8_noroll HISAF_BEV_SUP=1 HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=learned ;;
    *) echo "[ERR] 未知模型 $1"; return 1 ;;
  esac
}
task_of () { case "$1" in
  v8godview) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8Godview-Direct-v0";;
  *)         echo "Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8-Direct-v0";;
esac; }
arc_of () { case "$1" in
  v8full)    echo "outputs/paper_results/v8_full_seed$2";;
  v8godview) echo "outputs/paper_results/v8_godview_seed$2";;
  v8norisk)  echo "outputs/paper_results/v8_norisk_seed$2";;
  v8noroll)  echo "outputs/paper_results/v8_noroll_seed$2";;
esac; }

for pair in $QUEUE; do
  m="${pair%%:*}"; sd="${pair#*:}"
  ARC="$(arc_of "$m" "$sd")"
  if [ -z "$ARC" ]; then echo "[ERR] 未知模型 $m" | tee -a "$ST"; continue; fi
  if [ "$ARCHIVE" = "1" ] && [ -f "$ARC/checkpoints/agent_320000_final.pt" ]; then
    echo "[SKIP] $m seed$sd 已归档" | tee -a "$ST"; continue
  fi
  TASK="$(task_of "$m")"
  SUF="v8_${m#v8}_s${sd}"
  echo "===== [$(date +%H:%M)] $m seed$sd suffix=$SUF task=$TASK =====" | tee -a "$ST"
  PREV=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  T0=$SECONDS
  ( common_env; model_env "$m"
    export HISAF_EXPERIMENT_SUFFIX="$SUF"
    "${HISAF_PY}" scripts/skrl/train_bevsup.py --task "$TASK" --num_envs "$NUM_ENVS" --max_iterations "$MAXIT" --seed "$sd" $RV3
  ) > "/tmp/v8_${m}_s${sd}.log" 2>&1
  RC=$?
  WALL=$((SECONDS-T0))
  NEW=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  echo "$m seed$sd: exit=$RC wall=${WALL}s (maxit=$MAXIT, incl. ~60-90s startup) run=$NEW" | tee -a "$ST"
  if [ "$ARCHIVE" = "0" ]; then
    echo "[SMOKE] 不归档; 自检行:" | tee -a "$ST"
    grep -E "HiSAF..V8|HiSAF..V6|Oracle|BEVSup|obs_dim_expected|LiDAR|RuntimeError|Error|Traceback" "/tmp/v8_${m}_s${sd}.log" | head -24 | tee -a "$ST"
    if [ "$RC" -ne 0 ]; then
      echo "[SMOKE][FAIL] rc=$RC 尾部日志:" | tee -a "$ST"
      tail -40 "/tmp/v8_${m}_s${sd}.log" | tee -a "$ST"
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
    grep -E "HiSAF..V8|HiSAF..Oracle|BEVSup" "/tmp/v8_${m}_s${sd}.log" | head -6 >> "$ST"
  else
    echo "[FAIL] $m seed$sd rc=$RC newok=$NEWOK ckpt=$OKF (log: /tmp/v8_${m}_s${sd}.log)" | tee -a "$ST"
    tail -25 "/tmp/v8_${m}_s${sd}.log" | tee -a "$ST"
  fi
done
echo "===== v8 队列结束 $(date) =====" | tee -a "$ST"
