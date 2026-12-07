# V8 感知冒烟 (无shebang, bash 调用): 传感器 vs 解析 BEV 一致性 + 时序/密度/耗时 + 帧 dump
# 用法: bash scripts/hisaf/check_v8_scan.sh                 (16 env, 200 步, lidar 任务)
#       NUM_ENVS=256 STEPS=300 bash scripts/hisaf/check_v8_scan.sh
#       TASK=Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8Godview-Direct-v0 bash scripts/hisaf/check_v8_scan.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
NUM_ENVS="${NUM_ENVS:-16}"
STEPS="${STEPS:-200}"
CHECK_EVERY="${CHECK_EVERY:-10}"
TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8-Direct-v0}"
SCENARIO="${SCENARIO:--1}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/v8_check/${STAMP}}"
mkdir -p "$OUT/dump"
LOG="$OUT/check.log"
echo "[V8CHECK] task=$TASK num_envs=$NUM_ENVS steps=$STEPS out=$OUT"
(
  export PYTHONUNBUFFERED=1
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_BEV_XMIN=-4.0 HISAF_BEV_XMAX=4.0 HISAF_BEV_YMIN=-4.0 HISAF_BEV_YMAX=4.0
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
  export HISAF_YAW_CONTROL_MODE=goal_heading
  "${HISAF_PY}" scripts/hisaf/check_v8_scan.py --task "$TASK" --num_envs "$NUM_ENVS" --steps "$STEPS" --check_every "$CHECK_EVERY" --dump_dir "$OUT/dump" --scenario "$SCENARIO"
) > "$LOG" 2>&1
RC=$?
echo "[V8CHECK] exit=$RC  (full log: $LOG)"
grep -E "V8CHECK|HiSAF..V8|HiSAF..Oracle|Traceback|Error" "$LOG" | grep -v "^\[Warning\]" | head -80
if [ "$RC" -ne 0 ]; then echo "[V8CHECK][FAIL] tail:"; tail -30 "$LOG"; fi
if ls "$OUT/dump"/v8_dump_*.npz >/dev/null 2>&1; then
  "${HISAF_PY}" scripts/hisaf/render_v8_dump.py "$OUT/dump" --max 3 2>&1 | grep -E "render_v8_dump|png|Error" | head -8
fi
echo "[V8CHECK] out=$OUT"
