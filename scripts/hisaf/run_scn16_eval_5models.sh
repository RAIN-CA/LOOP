#!/usr/bin/env bash
# ============================================================
# 场景16(斜向随机,碰撞点锚定几何) 5模型消融评估 —— 用FINAL checkpoint(iter320000)
# full / no_velocity_token / no_future_rollout / no_goal_cross_attn_decoder / joint
# 精确run路径(避免glob串号), distractor开, speed 1.0-1.4, 多seed
# ============================================================
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

# ---- 精确run路径 + FINAL checkpoint(iter320000, 非best) ----
L="logs/skrl/hisaf_go2_avoidance_direct"
CKPT_full="outputs/paper_results/full_seed42/checkpoints/agent_320000_final.pt"
CKPT_novel="$L/2026-08-16_18-38-23_ppo_torch_ablation_no_velocity_token_v2_seed42/checkpoints/agent_320000.pt"
CKPT_noroll="$L/2026-08-17_04-26-15_ppo_torch_ablation_no_future_rollout_v2_seed42/checkpoints/agent_320000.pt"
CKPT_nogoal="$L/2026-08-18_05-22-40_ppo_torch_ablation_no_goal_cross_attn_decoder_v2_seed42/checkpoints/agent_320000.pt"
CKPT_joint="$L/2026-08-18_15-39-52_ppo_torch_ablation_no_velocity_token_no_future_rollout_v2_seed42/checkpoints/agent_320000.pt"

# ---- 校验checkpoint都存在 ----
MISS=0
for c in "$CKPT_full" "$CKPT_novel" "$CKPT_noroll" "$CKPT_nogoal" "$CKPT_joint"; do
  if [ ! -f "$c" ]; then echo "[MISS] $c"; MISS=$((MISS+1)); fi
done
if [ "$MISS" -gt 0 ]; then echo "[ABORT] $MISS 个checkpoint缺失"; exit 1; fi
echo "[OK] 5个FINAL checkpoint全部存在"

SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
TARGET_EP="${TARGET_EP:-3000}"
SPEED_MIN="${SPEED_MIN:-1.0}"
SPEED_MAX="${SPEED_MAX:-1.4}"
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandom-Direct-v0"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/scn16_eval/eval_final_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"
echo "[OUT] $OUT"

set_model_env () {
  local m="$1"
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  case "$m" in
    full)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=1 ;;
    no_velocity_token)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=1 HISAF_MODEL_FUTURE_STEPS=5
      export HISAF_MODEL_USE_VELOCITY_TOKEN=0
      export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1 ;;
    no_future_rollout)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_FUTURE_STEPS=0
      export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add
      export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1 ;;
    no_goal_cross_attn_decoder)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=1 HISAF_MODEL_FUTURE_STEPS=5
      export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add
      export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=0 ;;
    joint)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_FUTURE_STEPS=0
      export HISAF_MODEL_USE_VELOCITY_TOKEN=0
      export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1 ;;
  esac
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
}

run_one () {
  local m="$1" ckpt="$2" seed="$3"
  local json="$OUT/json/${m}_seed${seed}.json"
  local log="$OUT/logs/${m}_seed${seed}.log"
  [ -f "$json" ] && { echo "  skip $m seed$seed"; return 0; }
  echo "  run $m seed$seed ..."
  (
    set_model_env "$m"
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_EVAL_SCENARIO=16
    "${HISAF_PY}" scripts/skrl/eval.py \
      --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$ckpt" \
      --steps "$STEPS" --action_hold 1 --seed "$seed" \
      --target_episodes "$TARGET_EP" \
      --output_json "$json" \
      env.force_scenario=16 \
      env.dynamic_obstacle_min_speed="$SPEED_MIN" \
      env.dynamic_obstacle_max_speed="$SPEED_MAX" \
      env.distractor_enabled=true
  ) > "$log" 2>&1 || echo "  [WARN] failed $m seed$seed (see $log)"
}

for seed in $SEEDS; do
  run_one "full"                        "$CKPT_full"   "$seed"
  run_one "no_velocity_token"           "$CKPT_novel"  "$seed"
  run_one "no_future_rollout"           "$CKPT_noroll" "$seed"
  run_one "no_goal_cross_attn_decoder"  "$CKPT_nogoal" "$seed"
  run_one "joint"                       "$CKPT_joint"  "$seed"
done

"${HISAF_PY}" - "$OUT" "$SEEDS" << 'PY'
import json, glob, os, sys, statistics
out=sys.argv[1]; seeds=sys.argv[2].split()
models=["full","no_velocity_token","no_future_rollout","no_goal_cross_attn_decoder","joint"]
label={"full":"Full(完整)","no_velocity_token":"-velocity token","no_future_rollout":"-future rollout",
       "no_goal_cross_attn_decoder":"-goal cross-attn","joint":"-vel -rollout(joint)"}
print("\n"+"="*78)
print(f"场景16(斜向随机,碰撞点锚定) 5模型消融评估 [FINAL ckpt]  seeds={','.join(seeds)}")
print("="*78)
print(f"{'model':<28} {'success%':>16} {'collision%':>16}")
print("-"*78)
base_coll=None; rows={}
for m in models:
    su=[]; co=[]
    for s in seeds:
        f=os.path.join(out,"json",f"{m}_seed{s}.json")
        try:
            d=json.load(open(f)); dc=max(d.get("done_count",0),1)
            su.append(d.get("success_count",0)/dc*100)
            co.append(d.get("collision_count",0)/dc*100)
        except: pass
    if su:
        sm=statistics.mean(su); ss=statistics.stdev(su) if len(su)>1 else 0.0
        cm=statistics.mean(co); cs=statistics.stdev(co) if len(co)>1 else 0.0
        rows[m]=(sm,ss,cm,cs)
        if m=="full": base_coll=cm
        print(f"{label[m]:<28} {sm:>7.1f} +/- {ss:>4.1f}   {cm:>7.1f} +/- {cs:>4.1f}")
print("-"*78)
if base_coll is not None:
    print(f"\n{'model':<28} {'dCollision vs Full':>20}")
    for m in models:
        if m in rows:
            print(f"{label[m]:<28} {rows[m][2]-base_coll:>+18.1f}")
print("\n组件重要性: dCollision越大=该组件越关键")
PY
echo ""
echo ">>> done: $OUT"
