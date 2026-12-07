# V6.1 论文图拍摄 (无shebang, bash 调用): num_envs=1 + 俯拍相机, 每样本连拍 t..t+1.0s 六帧
# 用法: bash scripts/hisaf/run_v61_figshoot.sh
#      CKPT=/tmp/v61_mid.pt bash scripts/hisaf/run_v61_figshoot.sh   (中途ckpt拍摄)
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
CKPT="${CKPT:-outputs/paper_results/v61_full_seed42/checkpoints/agent_320000_final.pt}"
[ -f "$CKPT" ] || { echo "[ABORT] ckpt缺失: $CKPT"; exit 1; }
OUT="outputs/v6_eval/figure_shots"
mkdir -p "$OUT"
( unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK HISAF_VELPROBE HISAF_PROBE_ROLLOUT HISAF_PROBE_PRED_FROM_TAIL 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_MODEL_TYPE=v61_full HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=learned
  export HISAF_ROLLOUT_INTERVAL_STEPS=10 HISAF_V61_FLOW_GRID=8 HISAF_V61_MAX_DISP=2.5
  export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  export HISAF_BEV_XMIN=-2.0 HISAF_BEV_XMAX=2.0 HISAF_BEV_YMIN=-2.0 HISAF_BEV_YMAX=2.0
  export HISAF_YAW_CONTROL_MODE=goal_heading HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
  export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
  export HISAF_EVAL_SCENARIO=16
  export HISAF_FIGURE_CAM=1 HISAF_FIGURE_CAM_N=6 HISAF_FIGURE_CAM_OUT="$OUT" HISAF_FIGURE_CAM_COOLDOWN=60
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
  "${HISAF_PY}" scripts/skrl/eval_bevsup.py --task "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomOracleCam-Direct-v0" --num_envs 1 --checkpoint "$CKPT" --steps 460 --action_hold 1 --seed 42 --target_episodes 40 --output_json "$OUT/figshoot.json" --enable_cameras env.force_scenario=16 env.dynamic_obstacle_min_speed=0.90 env.dynamic_obstacle_max_speed=1.90 env.distractor_enabled=true
) > "$OUT/shoot.log" 2>&1 || echo "[WARN] shoot failed (see $OUT/shoot.log)"
grep -E "FigCam|Cam\]" "$OUT/shoot.log" | head -10
ls -1 "$OUT"/shot_*.npz 2>/dev/null
"${HISAF_PY}" scripts/hisaf/render_figure_strips.py "$OUT"
tar -czf ~/tmp/v61_figure_shots.tgz "$OUT" 2>/dev/null
ls -lh ~/tmp/v61_figure_shots.tgz
