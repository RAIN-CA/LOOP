# RA (reach-avoid) 安全滤波训练 (无shebang, bash 调用; ~10 min GPU; 不创建 logs/skrl run 目录)
# 用法: bash scripts/hisaf/run_ra_filter.sh            (SEED_TRAIN 默认 42; STEPS 默认 6000; FORCE=1 覆盖已有 ra_filter.pt)
set -uo pipefail
# (Isaac Lab 3.0: the interpreter is ${HISAF_PY} from _hisaf_bootstrap.sh; no conda env check needed)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
SEED_TRAIN="${SEED_TRAIN:-42}"
STEPS="${STEPS:-6000}"
NUM_ENVS="${NUM_ENVS:-1024}"
SECTORS="${SECTORS:-36}"
EPS="${EPS:-0.05}"
ARC="outputs/paper_results/c2_ray_seed${SEED_TRAIN}"
CKPT="${CKPT_OVERRIDE:-$ARC/checkpoints/agent_320000_final.pt}"
OUT="${OUT:-$ARC/ra/ra_filter.pt}"
ST="outputs/paper_results/v8_status.txt"
test -f "$CKPT" || { echo "[ABORT] ckpt缺失: $CKPT"; exit 1; }
if [ -f "$OUT" ] && [ "${FORCE:-0}" = "0" ]; then echo "[ABORT] exists: $OUT (FORCE=1 to overwrite)"; exit 1; fi
LOG="/tmp/ra_filter_s${SEED_TRAIN}.log"
echo "===== ra_filter $(date) ckpt=$CKPT out=$OUT steps=$STEPS sectors=$SECTORS eps=$EPS =====" | tee -a "$ST"
(
  export PYTHONUNBUFFERED=1
  unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK HISAF_RADAR_BEV_HISTORY_LEN HISAF_MODEL_HISTORY_LEN 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32 HISAF_MODEL_TYPE=ray_mlp HISAF_RAY_MAX_RANGE="${HISAF_RAY_MAX_RANGE:-4.0}"
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_ENABLED_SCENARIOS="1,2,3,4,5,6,7,8,15,16"      # training scenario mix (ABS trains the RA net in its training env)
  export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
  "${HISAF_PY}" scripts/hisaf/train_ra_filter.py --checkpoint "$CKPT" --out "$OUT" --num_envs "$NUM_ENVS" --steps "$STEPS" --sectors "$SECTORS" --eps "$EPS" --seed "$SEED_TRAIN"
) > "$LOG" 2>&1
RC=$?
grep -E "\[HiSAF\]\[RA\]|Traceback|Error" "$LOG" | tail -20 | tee -a "$ST"
echo "ra_filter: exit=$RC out=$OUT (log: $LOG)" | tee -a "$ST"
