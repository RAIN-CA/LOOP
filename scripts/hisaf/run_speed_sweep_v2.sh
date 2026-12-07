#!/usr/bin/env bash
# 速度扫描 v2: full(vel_token稳定版) vs noroll(configurable rollout关)
# 场景3(dynamic crossing, mirror左右各半天然双侧) + 速度扫描 + 1024env
# 新配置: DangerActiveStable task + 32x32 + 归一化
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

SCENARIO="${SCENARIO:-3}"
SPEEDS="${SPEEDS:-$(seq -f '%.1f' 0.3 0.1 2.1 | tr '\n' ' ')}"
SEED="${SEED:-42}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
GRID="${GRID:-32}"
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/eval_speed_sweep/sweep_v2_scn${SCENARIO}_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"

FULL_CKPT="${FULL_CKPT:-outputs/paper_results/full_seed42/checkpoints/best_agent.pt}"
NOROLL_RUN=$(ls -1dt logs/skrl/hisaf_go2_avoidance_direct/*no_future_rollout_v2_seed42*/ 2>/dev/null | head -1)
NOROLL_CKPT="${NOROLL_CKPT:-$NOROLL_RUN/checkpoints/best_agent.pt}"

echo "full ckpt:   $FULL_CKPT"
echo "noroll ckpt: $NOROLL_CKPT"
[ -f "$FULL_CKPT" ] || { echo "[ERR] full ckpt不存在: $FULL_CKPT"; exit 1; }
[ -f "$NOROLL_CKPT" ] || { echo "[ERR] noroll ckpt不存在: $NOROLL_CKPT"; exit 1; }

run_one () {
  local variant="$1" ckpt="$2" model_type="$3" rollout="$4" future_steps="$5" speed="$6"
  local json="$OUT/json/${variant}_speed${speed}_seed${SEED}.json"
  local log="$OUT/logs/${variant}_speed${speed}.log"
  [ -f "$json" ] && { echo "  skip: $variant v=$speed"; return 0; }
  echo "  run: $variant v=$speed (rollout=$rollout future_steps=$future_steps)"
  (
    export HISAF_USE_TRANSFORMER_MODEL=1
    export HISAF_MODEL_TYPE="$model_type"
    export HISAF_MODEL_GRID_SIZE="$GRID"
    export HISAF_MODEL_USE_FUTURE_ROLLOUT="$rollout"
    export HISAF_MODEL_FUTURE_STEPS="$future_steps"
    export HISAF_MODEL_USE_VELOCITY_TOKEN=1
    export HISAF_MODEL_VELOCITY_FUSION=add
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
    export HISAF_YAW_CONTROL_MODE="goal_heading"
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_EVAL_SCENARIO="$SCENARIO"
    "${HISAF_PY}" scripts/skrl/eval.py \
      --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$ckpt" \
      --steps "$STEPS" --action_hold 1 --seed "$SEED" \
      --output_json "$json" \
      env.force_scenario="$SCENARIO" \
      env.dynamic_obstacle_min_speed="$speed" \
      env.dynamic_obstacle_max_speed="$speed" \
      env.success_road_tolerance_m=0.0 \
      env.success_ignore_out_of_road=false \
      env.hard_road_tolerance_m=0.0
  ) > "$log" 2>&1 || echo "[WARN] failed: $variant v=$speed (see $log)"
}

echo "SWEEP scenario=$SCENARIO speeds=[$SPEEDS] seed=$SEED num_envs=$NUM_ENVS steps=$STEPS"
echo "OUT=$OUT"
for speed in $SPEEDS; do
  # full: vel_token模型(future rollout硬编码), 传future_steps=5占位(vel_token不读这个)
  run_one "full"   "$FULL_CKPT"   "temporal_predictive_lstm_vel_token" "1" "5" "$speed"
  # noroll: configurable + rollout关 + future_steps=0 (和训练时完全一致)
  run_one "noroll" "$NOROLL_CKPT" "configurable"                        "0" "0" "$speed"
done

"${HISAF_PY}" - "$OUT" "$SCENARIO" << 'PY'
import json, glob, os, sys, csv
out=sys.argv[1]; scn=sys.argv[2]; agg={}
for f in sorted(glob.glob(os.path.join(out,"json","*.json"))):
    base=os.path.basename(f)[:-5]
    try:
        variant, rest = base.split("_speed"); sp, sd = rest.split("_seed")
    except ValueError: continue
    d=json.load(open(f)); done=max(float(d.get("done_count",0)),1.0)
    succ=100.0*float(d.get("success_count",0))/done
    coll=100.0*float(d.get("collision_count",0))/done
    agg[(variant,float(sp))]=(succ,coll)
speeds=sorted({s for (_,s) in agg})
with open(os.path.join(out,"summary.csv"),"w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["speed","full_succ","full_coll","noroll_succ","noroll_coll","d_succ_full_minus_noroll"])
    for s in speeds:
        fu=agg.get(("full",s)); no=agg.get(("noroll",s))
        if fu and no:
            w.writerow([f"{s:.2f}",f"{fu[0]:.2f}",f"{fu[1]:.2f}",f"{no[0]:.2f}",f"{no[1]:.2f}",f"{fu[0]-no[0]:+.2f}"])
print(f"\n== Speed sweep scenario {scn}: FULL vs NOROLL (1024 env, mirror双侧) ==")
print(f"{'speed':>6} | {'FULL succ':>9} {'FULL coll':>9} | {'NR succ':>9} {'NR coll':>9} | {'dSucc':>7}")
print("-"*70)
for s in speeds:
    fu=agg.get(("full",s)); no=agg.get(("noroll",s))
    if fu and no:
        print(f"{s:>6.2f} | {fu[0]:>8.2f}% {fu[1]:>8.2f}% | {no[0]:>8.2f}% {no[1]:>8.2f}% | {fu[0]-no[0]:>+6.2f}")
print(f"\nCSV: {os.path.join(out,'summary.csv')}")
PY
echo ">>> done: $OUT"
