# V5 探针链 (无shebang, 请用 bash 调用): v5full 在 Pose 任务上跑 r(P,F|C) + 样本dump
# 用法: bash scripts/hisaf/run_v5_probe.sh          (默认 SCNS="16 18")
#       SCNS="16 17 18" bash scripts/hisaf/run_v5_probe.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
CKPT="outputs/paper_results/v5_full_seed42/checkpoints/agent_320000_final.pt"
[ -f "$CKPT" ] || { echo "[ABORT] v5full ckpt缺失: $CKPT"; exit 1; }
OUT="outputs/v5_eval/probe"
mkdir -p "$OUT"
task_of () { case "$1" in
  16) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomPose-Direct-v0";;
  17) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandomPose-Direct-v0";;
  18) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandomPose-Direct-v0";;
esac; }
for scn in ${SCNS:-16 18}; do
  json="$OUT/v5full_scn${scn}.json"
  echo "== probe scn$scn -> ${json%.json}_probe.json"
  ( unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
    unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
    unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_MODEL_ROLLOUT_MULTITOKEN HISAF_BEV_SUP 2>/dev/null || true
    export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
    export HISAF_MODEL_TYPE=v5_full HISAF_V5_DETACH_ROLLOUT=0
    export HISAF_YAW_CONTROL_MODE=goal_heading
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_EVAL_SCENARIO=$scn
    export HISAF_PROBE_ROLLOUT=1 HISAF_PROBE_STRIDE=5
    export HISAF_PROBE_EGO_DECOUPLE=1 HISAF_PROBE_EXPECT_OBS=12329
    export HISAF_BEV_XMIN=-2.0 HISAF_BEV_XMAX=2.0 HISAF_BEV_YMIN=-2.0 HISAF_BEV_YMAX=2.0
    export HISAF_PROBE_DUMP_DIR="$OUT/dump_scn${scn}" HISAF_PROBE_DUMP_N=24
    export MODEL_TYPE="$HISAF_MODEL_TYPE"
    "${HISAF_PY}" scripts/skrl/eval_bevsup.py --task "$(task_of "$scn")" --num_envs 256 --checkpoint "$CKPT" --steps 800 --action_hold 1 --seed 42 --target_episodes 600 --output_json "$json" env.force_scenario=$scn env.dynamic_obstacle_min_speed=0.90 env.dynamic_obstacle_max_speed=1.90 env.distractor_enabled=true
  ) > "$OUT/scn${scn}.log" 2>&1 || echo "[WARN] scn$scn failed (see $OUT/scn${scn}.log)"
  echo "-- probe rows:"
  cat "${json%.json}_probe.json" 2>/dev/null || tail -8 "$OUT/scn${scn}.log"
  echo ""
done
echo ">>> probe done. 渲染: "${HISAF_PY}" scripts/hisaf/render_rollout_viz_v5.py outputs/v5_eval/probe/dump_scn16"
