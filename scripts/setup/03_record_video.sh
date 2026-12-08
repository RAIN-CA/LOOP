#!/usr/bin/env bash
# HiSAF / LOOP -- record a play video of a LOOP adapter checkpoint through the Isaac Sim viewport
# camera (Isaac Lab 3.0 VideoRecorderCfg + Kit visualizer; see scripts/skrl/record.py).
#
# Usage (run from anywhere; the checkpoint is the one positional parameter):
#   bash scripts/setup/03_record_video.sh [CHECKPOINT]
#   bash scripts/setup/03_record_video.sh release/checkpoints/loop_seed43/agent_320000_final.pt
#   SCENARIO=17 VIDEO_LENGTH=600 bash scripts/setup/03_record_video.sh outputs/paper_results/v8_full_seed42/checkpoints/agent_320000_final.pt
#   GUI=1 bash scripts/setup/03_record_video.sh            # also open the Kit viewport (--viz kit) while recording
#
# Env-var parameters:
#   CHECKPOINT    default release/checkpoints/loop_seed43/agent_320000_final.pt (positional $1 wins)
#   SCENARIO      default 16        (16 diagonal, 17 head-on, 18 curve, 19 occluded, 9/10 multi, 20 gate)
#   VIDEO_LENGTH  default 900       (env steps at 50 Hz = one 18 s episode)
#   NUM_ENVS      default 1         (the camera follows env 0)
#   SEED          default 42
#   MODEL_TYPE    default v8_full   (HiSAF registry model type of the checkpoint)
#   OUTPUT_DIR    default <HISAF_ROOT>/outputs/videos/<stamp>_scn<SCENARIO>
#   FPS           default auto (50)
#   WIDTH/HEIGHT  default 1280/720
#   EXTRA         extra record.py arguments, e.g. EXTRA="--fixed_camera --no_distractors"
#   GUI           1 = open the Kit viewport as well (default 0 = headless capture)
#   TIMEOUT_S     default 3600
#
# Log: <HISAF_LOG_ROOT>/record/03_record_video_<stamp>.log (+ _kit.log = Kit's own log)
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../hisaf/_hisaf_bootstrap.sh"   # exports HISAF_PY, cds into HISAF_ROOT

CHECKPOINT="${1:-${CHECKPOINT:-release/checkpoints/loop_seed43/agent_320000_final.pt}}"
SCENARIO="${SCENARIO:-16}"
VIDEO_LENGTH="${VIDEO_LENGTH:-900}"
NUM_ENVS="${NUM_ENVS:-1}"
SEED="${SEED:-42}"
MODEL_TYPE="${MODEL_TYPE:-v8_full}"
WIDTH="${WIDTH:-1280}"
HEIGHT="${HEIGHT:-720}"
EXTRA="${EXTRA:-}"
GUI="${GUI:-0}"
TIMEOUT_S="${TIMEOUT_S:-3600}"
if [ -z "${HISAF_LOG_ROOT:-}" ]; then
  if [ -d /mnt/ssd2 ]; then HISAF_LOG_ROOT=/mnt/ssd2/HiSAF/logs; else HISAF_LOG_ROOT="$HISAF_ROOT/logs"; fi
fi
LOG_DIR="$HISAF_LOG_ROOT/record"
KIT_LOG_DIR="$ISAACLAB_ROOT/.venv/lib/python3.12/site-packages/isaacsim/kit/logs/Kit/IsaacLab/3.0"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/03_record_video_${STAMP}.log"
OUTPUT_DIR="${OUTPUT_DIR:-$HISAF_ROOT/outputs/videos/${STAMP}_scn${SCENARIO}}"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG") 2>&1

[ -e "$CHECKPOINT" ] || { echo "[ABORT] checkpoint not found: $CHECKPOINT (cwd=$(pwd))"; exit 1; }

ARGS=(--checkpoint "$CHECKPOINT" --scenario "$SCENARIO" --video_length "$VIDEO_LENGTH" --num_envs "$NUM_ENVS"
      --seed "$SEED" --model_type "$MODEL_TYPE" --output_dir "$OUTPUT_DIR" --width "$WIDTH" --height "$HEIGHT")
[ -n "${FPS:-}" ] && ARGS+=(--fps "$FPS")
[ "$GUI" = "1" ] && ARGS+=(--viz kit)
# shellcheck disable=SC2206
[ -n "$EXTRA" ] && ARGS+=($EXTRA)

echo "===== HiSAF record  $(date) ====="
echo "HISAF_PY=$HISAF_PY"
echo "CMD: $HISAF_PY scripts/skrl/record.py ${ARGS[*]}"
echo "LOG=$LOG"
echo "ISAACSIM_ASSET_ROOT=${ISAACSIM_ASSET_ROOT:-<unset -> cloud assets>}"
export PYTHONUNBUFFERED=1
T0=$SECONDS
timeout --signal=INT --kill-after=60 "$TIMEOUT_S" "$HISAF_PY" scripts/skrl/record.py "${ARGS[@]}"
rc=$?
echo "[record] rc=$rc wall=$((SECONDS-T0))s"
[ "$rc" = "124" ] && echo "[record][FAIL] timed out after ${TIMEOUT_S}s"
newest_kit="$(ls -t "$KIT_LOG_DIR"/*.log 2>/dev/null | head -1)"
[ -n "$newest_kit" ] && cp -f "$newest_kit" "${LOG%.log}_kit.log" && echo "[kit-log] -> ${LOG%.log}_kit.log"

FAILED=0
if grep -q "Traceback" "$LOG"; then
  echo "[record][FAIL] Traceback in log -- first occurrence:"; grep -n -m1 -A 25 "Traceback" "$LOG"; FAILED=1
fi
if grep -q "failed to load locomotion policy\|falling back to joint_pd_stand" "$LOG"; then
  echo "[record][FAIL] locomotion prior did not load"; FAILED=1
fi
if ls "$OUTPUT_DIR"/*.mp4 >/dev/null 2>&1; then
  echo "[record][OK] video(s):"; ls -l "$OUTPUT_DIR"/*.mp4
else
  echo "[record][FAIL] no mp4 under $OUTPUT_DIR"; FAILED=1
fi
echo "===== done $(date)  FAILED=$FAILED ====="
echo "log: $LOG"
exit "$FAILED"
