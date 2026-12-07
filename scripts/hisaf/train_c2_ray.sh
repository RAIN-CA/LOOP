# C2 训练链 (无shebang, bash 调用; 训练统一在 tmux train 窗口点火; 同一时间只允许一个训练队列)
# 射线观测 (REASAN 训练时几何: 3 圈x180, 单中心, 机体偏航系) + HiSAF 管线原样 (场景/奖励 RV3/PPO/3x3 指令/冻结 loco/goal-heading)
# 正式:  bash scripts/hisaf/train_c2_ray.sh                       (QUEUE 默认 c2ray:42)
# 冒烟:  MAXIT=20 ARCHIVE=0 bash scripts/hisaf/train_c2_ray.sh
set -uo pipefail
# (Isaac Lab 3.0: the interpreter is ${HISAF_PY} from _hisaf_bootstrap.sh; no conda env check needed)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
QUEUE="${QUEUE:-c2ray:42}"
MAXIT="${MAXIT:-10000}"
ARCHIVE="${ARCHIVE:-1}"
NUM_ENVS="${NUM_ENVS:-1024}"
RAY_RANGE="${RAY_RANGE:-4.0}"
L="logs/skrl/hisaf_go2_avoidance_direct"
RV3="env.reward_collision_weight=80.0 env.reward_dynamic_danger_zone_weight=12.0 env.reward_near_danger_weight=16.0 env.reward_danger_progress_decay=0.2"
ST="outputs/paper_results/v8_status.txt"
mkdir -p outputs/paper_results
echo "===== c2ray $(date) queue=[$QUEUE] maxit=$MAXIT archive=$ARCHIVE ray_range=$RAY_RANGE =====" >> "$ST"

common_env () {   # = train_v8_seed42.sh::common_env minus the BEV-supervision knobs, plus the ray-policy knobs
  export PYTHONUNBUFFERED=1
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_PROBE_ROLLOUT 2>/dev/null || true
  unset HISAF_V8_SCAN_CHECK HISAF_V8_DUMP_DIR HISAF_RADAR_BEV_HISTORY_LEN HISAF_MODEL_HISTORY_LEN 2>/dev/null || true
  unset HISAF_BEV_SUP_ORACLE HISAF_BEV_SUP_ORACLE_DIM HISAF_BEV_SUP_EXPECT_OBS 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_BEV_SUP=0                      # stock PPO: no future-BEV supervision (there is no BEV)
  export HISAF_MODEL_TYPE=ray_mlp HISAF_RAY_MAX_RANGE="$RAY_RANGE"
  export HISAF_ENABLED_SCENARIOS="1,2,3,4,5,6,7,8,15,16"
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
}
task_of () { echo "Isaac-HiSAF-Go2-Avoidance-VelHist-RayV8-Direct-v0"; }
arc_of () { case "$1" in
  c2ray) echo "outputs/paper_results/c2_ray_seed$2";;
esac; }

for pair in $QUEUE; do
  m="${pair%%:*}"; sd="${pair#*:}"
  ARC="$(arc_of "$m" "$sd")"
  if [ -z "$ARC" ]; then echo "[ERR] 未知模型 $m" | tee -a "$ST"; continue; fi
  if [ "$ARCHIVE" = "1" ] && [ -f "$ARC/checkpoints/agent_320000_final.pt" ]; then
    echo "[SKIP] $m seed$sd 已归档" | tee -a "$ST"; continue
  fi
  TASK="$(task_of "$m")"
  SUF="${m}_s${sd}"
  echo "===== [$(date +%H:%M)] $m seed$sd suffix=$SUF task=$TASK =====" | tee -a "$ST"
  PREV=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  T0=$SECONDS
  ( common_env
    export HISAF_EXPERIMENT_SUFFIX="$SUF"
    "${HISAF_PY}" scripts/skrl/train_baseline.py --task "$TASK" --num_envs "$NUM_ENVS" --max_iterations "$MAXIT" --seed "$sd" $RV3
  ) > "/tmp/c2_${m}_s${sd}.log" 2>&1
  RC=$?
  WALL=$((SECONDS-T0))
  NEW=$(ls -1dt "$L"/*/ 2>/dev/null | head -1)
  echo "$m seed$sd: exit=$RC wall=${WALL}s (maxit=$MAXIT) run=$NEW" | tee -a "$ST"
  if [ "$ARCHIVE" = "0" ]; then
    echo "[SMOKE] 不归档; 自检行:" | tee -a "$ST"
    grep -E "RayEnv|RayMLP|HISAF_MODEL_TYPE|Model class|BEVSup|obs_dim|RuntimeError|Error|Traceback" "/tmp/c2_${m}_s${sd}.log" | head -24 | tee -a "$ST"
    if [ "$RC" -ne 0 ]; then
      echo "[SMOKE][FAIL] rc=$RC 尾部日志:" | tee -a "$ST"
      tail -40 "/tmp/c2_${m}_s${sd}.log" | tee -a "$ST"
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
    grep -E "RayEnv|RayMLP|Model class" "/tmp/c2_${m}_s${sd}.log" | head -6 >> "$ST"
  else
    echo "[FAIL] $m seed$sd rc=$RC newok=$NEWOK ckpt=$OKF (log: /tmp/c2_${m}_s${sd}.log)" | tee -a "$ST"
    tail -25 "/tmp/c2_${m}_s${sd}.log" | tee -a "$ST"
  fi
done
echo "===== c2ray 队列结束 $(date) =====" | tee -a "$ST"
