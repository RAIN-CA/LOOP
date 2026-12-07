#!/usr/bin/env bash
# 压力测试: full vs noroll 在斜向随机(场景16) + 垂直(场景3)对照
# 都开distractor, 速度扫描, 512env
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

SCENARIOS="${SCENARIOS:-3 16}"
SPEEDS="${SPEEDS:-1.0 1.1 1.2 1.3 1.4}"
SEED="${SEED:-42}"
NUM_ENVS="${NUM_ENVS:-512}"
STEPS="${STEPS:-3000}"
TARGET_EPISODES="${TARGET_EPISODES:-3000}"
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/stress_test/stress_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"

FULL_CKPT="outputs/paper_results/full_seed42/checkpoints/best_agent.pt"
NOROLL_RUN=$(ls -1dt logs/skrl/hisaf_go2_avoidance_direct/*no_future_rollout_v2_seed42*/ | head -1)
NOROLL_CKPT="$NOROLL_RUN/checkpoints/best_agent.pt"
echo "full: $FULL_CKPT"
echo "noroll: $NOROLL_CKPT"

run_one () {
  local variant="$1" ckpt="$2" mtype="$3" rollout="$4" fsteps="$5" scn="$6" speed="$7"
  local json="$OUT/json/scn${scn}_${variant}_v${speed}.json"
  local log="$OUT/logs/scn${scn}_${variant}_v${speed}.log"
  [ -f "$json" ] && { echo "  skip: scn$scn $variant v=$speed"; return 0; }
  echo "  run: scn$scn $variant v=$speed"
  (
    export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_TYPE="$mtype"
    export HISAF_MODEL_GRID_SIZE=32 HISAF_MODEL_USE_FUTURE_ROLLOUT="$rollout" HISAF_MODEL_FUTURE_STEPS="$fsteps"
    export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1
    export HISAF_YAW_CONTROL_MODE="goal_heading"
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_EVAL_SCENARIO="$scn"
    "${HISAF_PY}" scripts/skrl/eval.py \
      --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$ckpt" \
      --steps "$STEPS" --action_hold 1 --seed "$SEED" \
      --target_episodes "$TARGET_EPISODES" \
      --output_json "$json" \
      env.force_scenario="$scn" \
      env.dynamic_obstacle_min_speed="$speed" env.dynamic_obstacle_max_speed="$speed" \
      env.distractor_enabled=true
  ) > "$log" 2>&1 || echo "[WARN] failed scn$scn $variant v=$speed"
}

for scn in $SCENARIOS; do
  for speed in $SPEEDS; do
    run_one "full"   "$FULL_CKPT"   "temporal_predictive_lstm_vel_token" "1" "5" "$scn" "$speed"
    run_one "noroll" "$NOROLL_CKPT" "configurable"                        "0" "0" "$scn" "$speed"
  done
done

# 汇总: 按场景分别呈现
"${HISAF_PY}" - "$OUT" << 'PY'
import json, glob, os, sys
out=sys.argv[1]; agg={}
for f in sorted(glob.glob(os.path.join(out,"json","*.json"))):
    b=os.path.basename(f)[:-5]  # scn16_full_v1.0
    parts=b.split("_")
    scn=parts[0].replace("scn",""); variant=parts[1]; speed=parts[2].replace("v","")
    try:
        d=json.load(open(f)); dc=max(d.get("done_count",0),1)
        agg[(scn,variant,float(speed))]=(d.get("success_count",0)/dc*100, d.get("collision_count",0)/dc*100)
    except: pass
scns=sorted({k[0] for k in agg}, key=int)
speeds=sorted({k[2] for k in agg})
for scn in scns:
    label={"3":"垂直横穿(可线性预测)","16":"斜向随机(需轨迹外推)","9":"双障碍","10":"三障碍"}.get(scn,scn)
    print(f"\n{'='*72}")
    print(f"场景{scn}: {label}")
    print(f"{'speed':>6} | {'FULL succ':>9} {'FULL coll':>9} | {'NR succ':>9} {'NR coll':>9} | {'dColl(F-NR)':>11}")
    print("-"*72)
    for sp in speeds:
        fu=agg.get((scn,"full",sp)); no=agg.get((scn,"noroll",sp))
        if fu and no:
            dcoll=fu[1]-no[1]
            print(f"{sp:>6.1f} | {fu[0]:>8.1f}% {fu[1]:>8.1f}% | {no[0]:>8.1f}% {no[1]:>8.1f}% | {dcoll:>+10.1f}")
    # 场景平均
    fus=[agg[(scn,"full",sp)] for sp in speeds if (scn,"full",sp) in agg]
    nos=[agg[(scn,"noroll",sp)] for sp in speeds if (scn,"noroll",sp) in agg]
    if fus and nos:
        import statistics
        print(f"{'平均':>6} | {statistics.mean(x[0] for x in fus):>8.1f}% {statistics.mean(x[1] for x in fus):>8.1f}% | {statistics.mean(x[0] for x in nos):>8.1f}% {statistics.mean(x[1] for x in nos):>8.1f}% | {statistics.mean(x[1] for x in fus)-statistics.mean(x[1] for x in nos):>+10.1f}")
print(f"\n{'='*72}")
print("结论: full(前瞻)在斜向随机场景应显著优于noroll(反应),垂直场景两者接近")
PY
echo ">>> done: $OUT"
