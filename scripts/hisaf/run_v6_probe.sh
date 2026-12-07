# V6 探针链 (无shebang, bash 调用): v6full 在 Oracle 任务上 r(P,Fw|C) + 样本dump
# 用法: bash scripts/hisaf/run_v6_probe.sh            (默认 SCNS="16 17 18")
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
CKPT="outputs/paper_results/v6_full_seed42/checkpoints/agent_320000_final.pt"
[ -f "$CKPT" ] || { echo "[ABORT] v6full ckpt缺失: $CKPT"; exit 1; }
OUT="outputs/v6_eval/probe"
mkdir -p "$OUT"
task_of () { case "$1" in
  16) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomOracle-Direct-v0";;
  17) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandomOracle-Direct-v0";;
  18) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandomOracle-Direct-v0";;
esac; }
for scn in ${SCNS:-16 17 18}; do
  json="$OUT/v6full_scn${scn}.json"
  echo "== probe scn$scn -> ${json%.json}_probe.json"
  ( unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
    unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
    unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_MODEL_ROLLOUT_MULTITOKEN 2>/dev/null || true
    unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK 2>/dev/null || true
    export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
    export HISAF_MODEL_TYPE=v6_full HISAF_V5_DETACH_ROLLOUT=0
    export HISAF_V6_TOKEN_SOURCE=learned
    export HISAF_ROLLOUT_INTERVAL_STEPS=10
    export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
    export HISAF_YAW_CONTROL_MODE=goal_heading
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_EVAL_SCENARIO=$scn
    export HISAF_PROBE_ROLLOUT=1 HISAF_PROBE_STRIDE=10
    export HISAF_PROBE_EGO_DECOUPLE=1 HISAF_PROBE_EXPECT_OBS=17449 HISAF_PROBE_POSE_OFFSET=12326
    export HISAF_BEV_XMIN=-2.0 HISAF_BEV_XMAX=2.0 HISAF_BEV_YMIN=-2.0 HISAF_BEV_YMAX=2.0
    export HISAF_PROBE_DUMP_DIR="$OUT/dump_scn${scn}" HISAF_PROBE_DUMP_N=24
    export MODEL_TYPE="$HISAF_MODEL_TYPE"
    "${HISAF_PY}" scripts/skrl/eval_bevsup.py --task "$(task_of "$scn")" --num_envs 256 --checkpoint "$CKPT" --steps 800 --action_hold 1 --seed 42 --target_episodes 600 --output_json "$json" env.force_scenario=$scn env.dynamic_obstacle_min_speed=0.90 env.dynamic_obstacle_max_speed=1.90 env.distractor_enabled=true
  ) > "$OUT/scn${scn}.log" 2>&1 || echo "[WARN] scn$scn failed (see $OUT/scn${scn}.log)"
  echo "-- probe rows:"
  cat "${json%.json}_probe.json" 2>/dev/null || tail -8 "$OUT/scn${scn}.log"
  echo ""
done
echo ">>> probe done. 渲染: "${HISAF_PY}" scripts/hisaf/render_rollout_viz_v5.py outputs/v6_eval/probe/dump_scn16 --sigmoid"
