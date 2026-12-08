#!/usr/bin/env bash
# HiSAF / LOOP -- smoke test of the Isaac Lab 3.0 port: a short headless play of the released
# LOOP adapter (V8, scenario 16), then a short video recording through scripts/skrl/record.py.
#
# Usage (run from anywhere; parameters as env vars):
#   bash scripts/setup/02_smoke_play.sh
#   STEPS=600 NUM_ENVS=8 bash scripts/setup/02_smoke_play.sh
#   PHASES="play" bash scripts/setup/02_smoke_play.sh            # only the play phase
#   PHASES="record" bash scripts/setup/02_smoke_play.sh          # only the short-video phase
#
# Env-var parameters:
#   CHECKPOINT   default release/checkpoints/loop_seed43/agent_320000_final.pt  (relative to HISAF_ROOT)
#   SCENARIO     default 16   (V8 eval scenario id: 16 diagonal, 17 head-on, 18 curve)
#   NUM_ENVS     default 4    (play phase)
#   STEPS        default 300  (play phase, env steps at 50 Hz)
#   VIDEO_STEPS  default 150  (record phase, env steps)
#   PHASES       default "play record"
#   TIMEOUT_S    default 1800 (per phase; the first run with cameras builds the RTX shader cache, ~3-5 min)
#
# Log: <HISAF_LOG_ROOT>/smoke/02_smoke_play_<stamp>.log  (success = no "Traceback" in the log)
#      + 02_smoke_play_<stamp>_{play,record}.log (full python output) and *_kit.log (Kit's own log)
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../hisaf/_hisaf_bootstrap.sh"   # exports HISAF_PY, cds into HISAF_ROOT

CHECKPOINT="${CHECKPOINT:-release/checkpoints/loop_seed43/agent_320000_final.pt}"
SCENARIO="${SCENARIO:-16}"
NUM_ENVS="${NUM_ENVS:-4}"
STEPS="${STEPS:-300}"
VIDEO_STEPS="${VIDEO_STEPS:-150}"
PHASES="${PHASES:-play record}"
TIMEOUT_S="${TIMEOUT_S:-1800}"
if [ -z "${HISAF_LOG_ROOT:-}" ]; then
  if [ -d /mnt/ssd2 ]; then HISAF_LOG_ROOT=/mnt/ssd2/HiSAF/logs; else HISAF_LOG_ROOT="$HISAF_ROOT/logs"; fi
fi
LOG_DIR="$HISAF_LOG_ROOT/smoke"
KIT_LOG_DIR="$ISAACLAB_ROOT/.venv/lib/python3.12/site-packages/isaacsim/kit/logs/Kit/IsaacLab/3.0"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/02_smoke_play_${STAMP}.log"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG") 2>&1

case "$SCENARIO" in
  9|10|16|17|18|19|20) TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-Scn${SCENARIO}OracleV8-Direct-v0}" ;;
  *) TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8-Direct-v0}" ;;
esac
[ -f "$CHECKPOINT" ] || { echo "[ABORT] checkpoint not found: $CHECKPOINT (cwd=$(pwd))"; exit 1; }

echo "===== HiSAF smoke  $(date)  phases=[$PHASES] ====="
echo "HISAF_ROOT=$HISAF_ROOT  HISAF_PY=$HISAF_PY"
echo "TASK=$TASK  CHECKPOINT=$CHECKPOINT  NUM_ENVS=$NUM_ENVS  STEPS=$STEPS  VIDEO_STEPS=$VIDEO_STEPS  TIMEOUT_S=$TIMEOUT_S"
echo "ISAACSIM_ASSET_ROOT=${ISAACSIM_ASSET_ROOT:-<unset -> cloud assets>}"
for rel in Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd Isaac/Environments/Grid/default_environment.usd; do
  f="${ISAACSIM_ASSET_ROOT:-/nonexistent}/$rel"
  [ -f "$f" ] && echo "  asset OK      $f ($(stat -c %s "$f") bytes)" || echo "  asset MISSING $f  (Isaac Lab will try the cloud asset server)"
done
echo "LOG=$LOG"
"$HISAF_PY" - <<'PY' || { echo "[ABORT] venv import check failed"; exit 1; }
import importlib.metadata as m, torch
print("  " + "  ".join(f"{p} {m.version(p)}" for p in ("isaacsim", "isaaclab", "skrl", "moviepy", "hisaf")) + f"  torch {torch.__version__} cuda={torch.cuda.is_available()}")
PY

phase_enabled() { case " $PHASES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
FAILED=0

# V8 / LOOP runtime contract (identical to scripts/hisaf/run_v8_matrix_x.sh::set_v8_env and record.py)
set_v8_env() {
  export PYTHONUNBUFFERED=1
  unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK HISAF_PROBE_ROLLOUT HISAF_VELPROBE HISAF_FIGURE_CAM \
        HISAF_PROBE_PRED_FROM_TAIL HISAF_V8_SCAN_CHECK HISAF_V8_DUMP_DIR 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_MODEL_TYPE=v8_full MODEL_TYPE=v8_full HISAF_V5_DETACH_ROLLOUT=0
  export HISAF_V6_TOKEN_SOURCE=learned
  export HISAF_ROLLOUT_INTERVAL_STEPS=10 HISAF_V61_FLOW_GRID=16 HISAF_V61_MAX_DISP=2.5
  export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  export HISAF_BEV_XMIN=-4.0 HISAF_BEV_XMAX=4.0 HISAF_BEV_YMIN=-4.0 HISAF_BEV_YMAX=4.0
  export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
}

copy_kit_log() {  # $1 = destination path; copies Kit's newest log (written under the venv, deep path)
  local newest
  newest="$(ls -t "$KIT_LOG_DIR"/*.log 2>/dev/null | head -1)"
  if [ -n "$newest" ]; then cp -f "$newest" "$1" && echo "[kit-log] $newest -> $1 ($(stat -c %s "$1") bytes)"; fi
}

check_log_tail() {  # $1 = phase log
  if grep -q "Traceback" "$1"; then
    echo "[$2][FAIL] Traceback found -- first occurrence:"
    grep -n -m1 -A 25 "Traceback" "$1"
    return 1
  fi
  if grep -q "failed to load locomotion policy\|falling back to joint_pd_stand" "$1"; then
    echo "[$2][FAIL] locomotion prior did not load (robot would only stand):"; grep -n "locomotion" "$1" | head -5
    return 1
  fi
  grep -n "locomotion adapter loaded" "$1" | head -1
  return 0
}

# ---------------------------------------------------------------- play (headless, no video)
if phase_enabled play; then
  PLAY_LOG="$LOG_DIR/02_smoke_play_${STAMP}_play.log"
  echo "----- [play] $STEPS steps x $NUM_ENVS envs, headless, $TASK -----"
  T0=$SECONDS
  ( set_v8_env
    export HISAF_PLAY_MAX_STEPS="$STEPS"
    timeout --signal=INT --kill-after=60 "$TIMEOUT_S" \
      "$HISAF_PY" scripts/skrl/play.py --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$CHECKPOINT" --seed 42 \
      env.dynamic_obstacle_min_speed=0.90 env.dynamic_obstacle_max_speed=1.90 env.distractor_enabled=true
  ) > "$PLAY_LOG" 2>&1
  rc=$?
  echo "[play] rc=$rc wall=$((SECONDS-T0))s log=$PLAY_LOG"
  [ "$rc" = "124" ] && echo "[play][FAIL] timed out after ${TIMEOUT_S}s"
  copy_kit_log "$LOG_DIR/02_smoke_play_${STAMP}_play_kit.log"
  grep -n "HiSAF\]\|\[INFO\]: Loading\|Time taken\|Reached HISAF_PLAY_MAX_STEPS" "$PLAY_LOG" | tail -40
  check_log_tail "$PLAY_LOG" play || FAILED=1
  grep -q "Reached HISAF_PLAY_MAX_STEPS" "$PLAY_LOG" && echo "[play][OK] completed $STEPS steps" || { echo "[play][FAIL] did not reach $STEPS steps"; FAILED=1; }
fi

# ---------------------------------------------------------------- record (short clip)
if phase_enabled record && [ "$FAILED" -eq 0 ]; then
  REC_LOG="$LOG_DIR/02_smoke_play_${STAMP}_record.log"
  OUT_DIR="$HISAF_ROOT/outputs/videos/${STAMP}_smoke_scn${SCENARIO}"
  echo "----- [record] $VIDEO_STEPS-step clip -> $OUT_DIR -----"
  T0=$SECONDS
  timeout --signal=INT --kill-after=60 "$TIMEOUT_S" \
    "$HISAF_PY" scripts/skrl/record.py --checkpoint "$CHECKPOINT" --scenario "$SCENARIO" --num_envs 1 \
      --video_length "$VIDEO_STEPS" --output_dir "$OUT_DIR" > "$REC_LOG" 2>&1
  rc=$?
  echo "[record] rc=$rc wall=$((SECONDS-T0))s log=$REC_LOG"
  [ "$rc" = "124" ] && echo "[record][FAIL] timed out after ${TIMEOUT_S}s"
  copy_kit_log "$LOG_DIR/02_smoke_play_${STAMP}_record_kit.log"
  grep -n "HiSAF\]\[record\]\|HiSAF\]\[video\]\|HiSAF\]\[setup\]\|locomotion adapter\|Time taken\|VIDEO" "$REC_LOG" | tail -30
  check_log_tail "$REC_LOG" record || FAILED=1
  if ls "$OUT_DIR"/*.mp4 >/dev/null 2>&1; then
    ls -l "$OUT_DIR"/*.mp4
    "$HISAF_PY" - "$OUT_DIR" <<'PY' || true
import sys, glob, os
try:
    import imageio_ffmpeg
    print("imageio-ffmpeg:", imageio_ffmpeg.get_ffmpeg_version())
except Exception as e:
    print("imageio-ffmpeg probe skipped:", e)
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.mp4"))):
    print(f"[record][OK] {p}  {os.path.getsize(p)/1e6:.2f} MB")
PY
  else
    echo "[record][FAIL] no mp4 under $OUT_DIR"; FAILED=1
  fi
fi

echo "===== done $(date)  FAILED=$FAILED ====="
echo "log: $LOG"
exit "$FAILED"
