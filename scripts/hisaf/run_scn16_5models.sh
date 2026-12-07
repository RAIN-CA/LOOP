#!/usr/bin/env bash
# 场景16(斜向随机OOD) 5模型公平评估: full + 4消融
# 每个模型精确匹配训练开关(已验证checkpoint维度)
# 固定episode数 + 相同seed42 + distractor开 + 速度1.0-1.4随机
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

SEED="${SEED:-42}"
NUM_ENVS="${NUM_ENVS:-512}"
STEPS="${STEPS:-4000}"
TARGET_EPISODES="${TARGET_EPISODES:-3000}"
SPEED_MIN="${SPEED_MIN:-1.0}"
SPEED_MAX="${SPEED_MAX:-1.4}"
SCN=16
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-DangerActiveStable-Direct-v0"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/scn16_5models/eval_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"

LOGROOT="logs/skrl/hisaf_go2_avoidance_direct"
FULL_CKPT="outputs/paper_results/full_seed42/checkpoints/best_agent.pt"
ckpt_of () { ls -1dt "$LOGROOT"/*ablation_"$1"_v2_seed42*/ 2>/dev/null | head -1; }
NOVEL="$(ckpt_of no_velocity_token)/checkpoints/best_agent.pt"
NOROLL="$(ckpt_of no_future_rollout)/checkpoints/best_agent.pt"
NOGOAL="$(ckpt_of no_goal_cross_attn_decoder)/checkpoints/best_agent.pt"
JOINT="$(ckpt_of no_velocity_token_no_future_rollout)/checkpoints/best_agent.pt"

echo "checkpoints:"
for v in "FULL:$FULL_CKPT" "NOVEL:$NOVEL" "NOROLL:$NOROLL" "NOGOAL:$NOGOAL" "JOINT:$JOINT"; do
  name="${v%%:*}"; path="${v#*:}"
  [ -f "$path" ] && echo "  ✓ $name" || { echo "  ✗ $name 缺失: $path"; exit 1; }
done

# run_one: 全开关参数化
# args: variant ckpt mtype future_steps rollout vel_token vel_fusion goal_attn
run_one () {
  local variant="$1" ckpt="$2" mtype="$3" fsteps="$4" rollout="$5" veltok="$6" velfus="$7" goalattn="$8"
  local json="$OUT/json/${variant}.json"
  local log="$OUT/logs/${variant}.log"
  [ -f "$json" ] && { echo "  skip: $variant"; return 0; }
  echo "  run: $variant (fsteps=$fsteps rollout=$rollout veltok=$veltok velfus=$velfus goalattn=$goalattn)"
  (
    export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_TYPE="$mtype"
    export HISAF_MODEL_GRID_SIZE=32
    export HISAF_MODEL_FUTURE_STEPS="$fsteps"
    export HISAF_MODEL_USE_FUTURE_ROLLOUT="$rollout"
    export HISAF_MODEL_USE_VELOCITY_TOKEN="$veltok"
    export HISAF_MODEL_VELOCITY_FUSION="$velfus"
    export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER="$goalattn"
    export HISAF_MODEL_USE_TIME_EMBEDDING=1
    export HISAF_MODEL_USE_TRANSFORMER_DECODER=1
    export HISAF_YAW_CONTROL_MODE="goal_heading"
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_EVAL_SCENARIO="$SCN"
    "${HISAF_PY}" scripts/skrl/eval.py \
      --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$ckpt" \
      --steps "$STEPS" --action_hold 1 --seed "$SEED" \
      --target_episodes "$TARGET_EPISODES" \
      --output_json "$json" \
      env.force_scenario="$SCN" \
      env.dynamic_obstacle_min_speed="$SPEED_MIN" env.dynamic_obstacle_max_speed="$SPEED_MAX" \
      env.distractor_enabled=true
  ) > "$log" 2>&1 || echo "[WARN] failed: $variant (see $log)"
}

echo ""
echo "=== 场景16 5模型评估 (seed=$SEED, target_ep=$TARGET_EPISODES, speed=$SPEED_MIN-$SPEED_MAX) ==="
#        variant  ckpt        mtype                                 fsteps rollout veltok velfus goalattn
run_one "full"    "$FULL_CKPT" "temporal_predictive_lstm_vel_token"  5     1       1      add    1
run_one "no_velocity_token"          "$NOVEL"  "configurable" 5 1 0 none 1
run_one "no_future_rollout"          "$NOROLL" "configurable" 0 0 1 add  1
run_one "no_goal_cross_attn_decoder" "$NOGOAL" "configurable" 5 1 1 add  0
run_one "joint_no_vel_no_roll"       "$JOINT"  "configurable" 0 0 0 none 1

echo ""
echo "=== 汇总: 场景16 (OOD斜向随机) 5模型对比 ==="
"${HISAF_PY}" - "$OUT" << 'PY'
import json, glob, os, sys
out=sys.argv[1]; rows={}
order=["full","no_velocity_token","no_future_rollout","no_goal_cross_attn_decoder","joint_no_vel_no_roll"]
labels={"full":"Full (完整)","no_velocity_token":"w/o velocity token",
        "no_future_rollout":"w/o future rollout","no_goal_cross_attn_decoder":"w/o goal cross-attn",
        "joint_no_vel_no_roll":"w/o vel & rollout"}
for v in order:
    f=os.path.join(out,"json",f"{v}.json")
    if os.path.exists(f):
        d=json.load(open(f)); dc=max(d.get("done_count",0),1)
        rows[v]=(d.get("success_count",0)/dc*100, d.get("collision_count",0)/dc*100, int(dc))
print(f"{'model':>28} | {'success':>8} | {'collision':>9} | {'episodes':>8} | {'dColl vs full':>13}")
print("-"*85)
full_coll=rows.get("full",(0,0,0))[1]
for v in order:
    if v in rows:
        s,c,n=rows[v]
        dc=c-full_coll
        mark=" (baseline)" if v=="full" else f" {dc:+.1f}"
        print(f"{labels[v]:>28} | {s:>7.1f}% | {c:>8.1f}% | {n:>8} |{mark:>13}")
print("\n各消融碰撞率 vs full: 正值=消融后碰撞增加(该组件有用)")
print("预期: w/o future rollout 碰撞明显增加(前瞻对OOD泛化关键)")
PY
echo ">>> done: $OUT"
