#!/usr/bin/env bash
# 场景16 5模型 × 多seed 评估: 输出均值±标准差(区分真实差异vs随机波动)
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-4000}"
TARGET_EPISODES="${TARGET_EPISODES:-3000}"
SPEED_MIN="${SPEED_MIN:-1.0}"
SPEED_MAX="${SPEED_MAX:-1.4}"
SCN=16
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/scn16_5models/multiseed_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"

LOGROOT="logs/skrl/hisaf_go2_avoidance_direct"
FULL_CKPT="outputs/paper_results/full_seed42/checkpoints/best_agent.pt"
ckpt_of () { ls -1dt "$LOGROOT"/*ablation_"$1"_v2_seed42*/ 2>/dev/null | head -1; }
NOVEL="$(ckpt_of no_velocity_token)/checkpoints/best_agent.pt"
NOROLL="$(ckpt_of no_future_rollout)/checkpoints/best_agent.pt"
NOGOAL="$(ckpt_of no_goal_cross_attn_decoder)/checkpoints/best_agent.pt"
JOINT="$(ckpt_of no_velocity_token_no_future_rollout)/checkpoints/best_agent.pt"

run_one () {
  local variant="$1" ckpt="$2" mtype="$3" fsteps="$4" rollout="$5" veltok="$6" velfus="$7" goalattn="$8" seed="$9"
  local json="$OUT/json/${variant}_seed${seed}.json"
  local log="$OUT/logs/${variant}_seed${seed}.log"
  [ -f "$json" ] && { echo "  skip: $variant seed$seed"; return 0; }
  echo "  run: $variant seed$seed"
  (
    export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_TYPE="$mtype" HISAF_MODEL_GRID_SIZE=32
    export HISAF_MODEL_FUTURE_STEPS="$fsteps" HISAF_MODEL_USE_FUTURE_ROLLOUT="$rollout"
    export HISAF_MODEL_USE_VELOCITY_TOKEN="$veltok" HISAF_MODEL_VELOCITY_FUSION="$velfus"
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER="$goalattn"
    export HISAF_MODEL_USE_TIME_EMBEDDING=1 HISAF_MODEL_USE_TRANSFORMER_DECODER=1
    export HISAF_YAW_CONTROL_MODE="goal_heading"
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_EVAL_SCENARIO="$SCN"
    "${HISAF_PY}" scripts/skrl/eval.py \
      --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$ckpt" \
      --steps "$STEPS" --action_hold 1 --seed "$seed" \
      --target_episodes "$TARGET_EPISODES" \
      --output_json "$json" \
      env.force_scenario="$SCN" \
      env.dynamic_obstacle_min_speed="$SPEED_MIN" env.dynamic_obstacle_max_speed="$SPEED_MAX" \
      env.distractor_enabled=true
  ) > "$log" 2>&1 || echo "[WARN] failed: $variant seed$seed"
}

echo "=== 场景16 5模型 × seeds=[$SEEDS] ==="
for seed in $SEEDS; do
  echo "--- seed $seed ---"
  run_one "full"    "$FULL_CKPT" "temporal_predictive_lstm_vel_token"  5 1 1 add  1 "$seed"
  run_one "no_velocity_token"          "$NOVEL"  "configurable" 5 1 0 none 1 "$seed"
  run_one "no_future_rollout"          "$NOROLL" "configurable" 0 0 1 add  1 "$seed"
  run_one "no_goal_cross_attn_decoder" "$NOGOAL" "configurable" 5 1 1 add  0 "$seed"
  run_one "joint_no_vel_no_roll"       "$JOINT"  "configurable" 0 0 0 none 1 "$seed"
done

echo ""
echo "=== 汇总: 场景16 多seed 均值±标准差 ==="
"${HISAF_PY}" - "$OUT" << 'PY'
import json, glob, os, sys, statistics
out=sys.argv[1]
order=["full","no_velocity_token","no_future_rollout","no_goal_cross_attn_decoder","joint_no_vel_no_roll"]
labels={"full":"Full (完整)","no_velocity_token":"w/o velocity token",
        "no_future_rollout":"w/o future rollout","no_goal_cross_attn_decoder":"w/o goal cross-attn",
        "joint_no_vel_no_roll":"w/o vel & rollout"}
data={v:{"succ":[],"coll":[]} for v in order}
for f in glob.glob(os.path.join(out,"json","*.json")):
    b=os.path.basename(f)[:-5]
    v=b.rsplit("_seed",1)[0]
    if v in data:
        d=json.load(open(f)); dc=max(d.get("done_count",0),1)
        data[v]["succ"].append(d.get("success_count",0)/dc*100)
        data[v]["coll"].append(d.get("collision_count",0)/dc*100)
def ms(x): return (statistics.mean(x), statistics.pstdev(x) if len(x)>1 else 0.0)
print(f"{'model':>28} | {'success(mean±std)':>18} | {'collision(mean±std)':>20} | {'n_seed':>6}")
print("-"*82)
full_c=ms(data["full"]["coll"])[0] if data["full"]["coll"] else 0
for v in order:
    if data[v]["succ"]:
        sm,ss=ms(data[v]["succ"]); cm,cs=ms(data[v]["coll"]); n=len(data[v]["succ"])
        print(f"{labels[v]:>28} | {sm:>7.1f}±{ss:>4.1f}%      | {cm:>7.1f}±{cs:>4.1f}%         | {n:>6}")
print("\n各消融碰撞均值 vs full碰撞均值,看差异是否 > 标准差(显著性)")
PY
echo ">>> done: $OUT"
