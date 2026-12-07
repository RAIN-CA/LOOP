# V6 速度可解码性探针 (无shebang, bash 调用): scn16 上 dump hidden+真值速度并回归
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
CKPT="outputs/paper_results/v6_full_seed42/checkpoints/agent_320000_final.pt"
[ -f "$CKPT" ] || { echo "[ABORT] ckpt缺失"; exit 1; }
OUT="outputs/v6_eval/velprobe"
mkdir -p "$OUT"
( unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK HISAF_PROBE_ROLLOUT 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_MODEL_TYPE=v6_full HISAF_V5_DETACH_ROLLOUT=0 HISAF_V6_TOKEN_SOURCE=learned
  export HISAF_ROLLOUT_INTERVAL_STEPS=10
  export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  export HISAF_BEV_XMIN=-2.0 HISAF_BEV_XMAX=2.0 HISAF_BEV_YMIN=-2.0 HISAF_BEV_YMAX=2.0
  export HISAF_YAW_CONTROL_MODE=goal_heading HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
  export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
  export HISAF_EVAL_SCENARIO=16
  export HISAF_VELPROBE=1 HISAF_VELPROBE_OUT="$OUT/velprobe_scn16.npz"
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
  "${HISAF_PY}" scripts/skrl/eval_bevsup.py --task "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomOracle-Direct-v0" --num_envs 256 --checkpoint "$CKPT" --steps 800 --action_hold 1 --seed 42 --target_episodes 600 --output_json "$OUT/velprobe_scn16.json" env.force_scenario=16 env.dynamic_obstacle_min_speed=0.90 env.dynamic_obstacle_max_speed=1.90 env.distractor_enabled=true
) > "$OUT/scn16.log" 2>&1 || echo "[WARN] eval failed (see $OUT/scn16.log)"
grep -E "VelProbe" "$OUT/scn16.log" | head -3
"${HISAF_PY}" scripts/hisaf/velprobe_regress.py "$OUT/velprobe_scn16.npz"
