# V7 探针链: r(P,F|C) + 样本dump。V7 预测原生 [0,1],APPLY_SIGMOID=0、渲染不加 --sigmoid。
# 用法: bash scripts/hisaf/run_v7_probe.sh
# 短跑体检: CKPT=logs/skrl/.../checkpoints/agent_64000.pt SCNS="16" bash scripts/hisaf/run_v7_probe.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
CKPT="${CKPT:-outputs/paper_results/v7_full_seed42/checkpoints/agent_320000_final.pt}"
[ -f "$CKPT" ] || { echo "[ABORT] ckpt缺失: $CKPT"; exit 1; }
MODEL="${MODEL:-v7_full}"
OUT="${OUT:-outputs/v7_eval/probe}"
mkdir -p "$OUT"
task_of () { case "$1" in
  16) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16OracleV7-Direct-v0";;
  17) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17OracleV7-Direct-v0";;
  18) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18OracleV7-Direct-v0";;
esac; }
for scn in ${SCNS:-16 17 18}; do
  json="$OUT/${MODEL}_scn${scn}.json"
  echo "== probe scn$scn -> ${json%.json}_probe.json"
  ( unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
    unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
    unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_MODEL_ROLLOUT_MULTITOKEN 2>/dev/null || true
    unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK 2>/dev/null || true
    export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=48
    export HISAF_MODEL_TYPE="$MODEL" HISAF_V5_DETACH_ROLLOUT=0
    export HISAF_V6_TOKEN_SOURCE=learned
    export HISAF_ROLLOUT_INTERVAL_STEPS=10
    export HISAF_V61_FLOW_GRID=16 HISAF_V61_MAX_DISP=4.5 HISAF_V61_EXPOSE=1
    export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
    export HISAF_YAW_CONTROL_MODE=goal_heading
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_EVAL_SCENARIO=$scn
    export HISAF_PROBE_ROLLOUT=1 HISAF_PROBE_STRIDE=10 HISAF_PROBE_APPLY_SIGMOID=0
    export HISAF_PROBE_EGO_DECOUPLE=1 HISAF_PROBE_EXPECT_OBS=39209 HISAF_PROBE_POSE_OFFSET=27686
    export HISAF_BEV_XMIN=-3.5 HISAF_BEV_XMAX=3.5 HISAF_BEV_YMIN=-3.5 HISAF_BEV_YMAX=3.5
    export HISAF_PROBE_DUMP_DIR="$OUT/dump_scn${scn}" HISAF_PROBE_DUMP_N=24
    export MODEL_TYPE="$HISAF_MODEL_TYPE"
    "${HISAF_PY}" scripts/skrl/eval_bevsup.py --task "$(task_of "$scn")" --num_envs 256 --checkpoint "$CKPT" --steps 800 --action_hold 1 --seed 42 --target_episodes 600 --output_json "$json" env.force_scenario=$scn env.dynamic_obstacle_min_speed=0.90 env.dynamic_obstacle_max_speed=1.90 env.distractor_enabled=true
  ) > "$OUT/scn${scn}.log" 2>&1 || echo "[WARN] scn$scn failed (see $OUT/scn${scn}.log)"
  echo "-- probe rows:"
  cat "${json%.json}_probe.json" 2>/dev/null || tail -12 "$OUT/scn${scn}.log"
  echo ""
done
echo ">>> 渲染: HISAF_BEV_XMIN=-3.5 HISAF_BEV_XMAX=3.5 HISAF_BEV_YMIN=-3.5 HISAF_BEV_YMAX=3.5 "${HISAF_PY}" scripts/hisaf/render_rollout_viz_v5.py $OUT/dump_scn16 --grid 48"
