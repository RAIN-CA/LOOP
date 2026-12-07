#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

L="logs/skrl/hisaf_go2_avoidance_direct"
CKPT_bevsup="outputs/paper_results/full_bevsup_seed42/checkpoints/agent_320000_final.pt"
CKPT_noroll="$L/2026-08-17_04-26-15_ppo_torch_ablation_no_future_rollout_v2_seed42/checkpoints/agent_320000.pt"
CKPT_joint="$L/2026-08-18_15-39-52_ppo_torch_ablation_no_velocity_token_no_future_rollout_v2_seed42/checkpoints/agent_320000.pt"
CKPT_oldfull="outputs/paper_results/full_seed42/checkpoints/agent_320000_final.pt"

MODELS="${MODELS:-bevsup noroll}"
SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
TARGET_EP="${TARGET_EP:-3000}"
SPEED_MIN="${SPEED_MIN:-0.30}"
SPEED_MAX="${SPEED_MAX:-1.20}"
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandom-Direct-v0"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/scn16_eval/bevsup_cmp_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"
echo "[OUT] $OUT  models=[$MODELS] speed=$SPEED_MIN-$SPEED_MAX"

ckpt_of () {
  case "$1" in
    bevsup)  echo "$CKPT_bevsup" ;;
    noroll)  echo "$CKPT_noroll" ;;
    joint)   echo "$CKPT_joint" ;;
    oldfull) echo "$CKPT_oldfull" ;;
    *) echo ""; ;;
  esac
}

MISS=0
for m in $MODELS; do
  c="$(ckpt_of "$m")"
  [ -n "$c" ] && [ -f "$c" ] || { echo "[MISS] $m -> $c"; MISS=$((MISS+1)); }
done
[ "$MISS" -eq 0 ] || { echo "[ABORT] checkpoint缺失"; exit 1; }
echo "[OK] checkpoints齐"

set_model_env () {
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  case "$1" in
    bevsup)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token_goalfree ;;
    oldfull)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=1 ;;
    noroll)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_FUTURE_STEPS=0
      export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add
      export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1 ;;
    joint)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_FUTURE_STEPS=0
      export HISAF_MODEL_USE_VELOCITY_TOKEN=0
      export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1 ;;
  esac
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
}

run_one () {
  local m="$1" seed="$2" ckpt json log
  ckpt="$(ckpt_of "$m")"
  json="$OUT/json/${m}_seed${seed}.json"
  log="$OUT/logs/${m}_seed${seed}.log"
  [ -f "$json" ] && { echo "  skip $m seed$seed"; return 0; }
  echo "  run $m seed$seed ..."
  (
    set_model_env "$m"
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_EVAL_SCENARIO=16
    unset HISAF_PROBE_ROLLOUT HISAF_BEV_SUP 2>/dev/null || true
    "${HISAF_PY}" scripts/skrl/eval_bevsup.py \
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
  for m in $MODELS; do
    run_one "$m" "$seed"
  done
done

"${HISAF_PY}" - "$OUT" "$SEEDS" "$MODELS" << 'PY'
import json, os, sys, statistics
out=sys.argv[1]; seeds=sys.argv[2].split(); models=sys.argv[3].split()
label={"bevsup":"Full+BEV监督(goalfree)","noroll":"-future rollout","joint":"joint(-vel-roll)","oldfull":"旧Full(无监督)"}
print("\n"+"="*74)
print(f"场景16 对比 [FINAL ckpt] seeds={','.join(seeds)}")
print("="*74)
print(f"{'model':<26} {'success%':>16} {'collision%':>16}")
print("-"*74)
for m in models:
    su=[]; co=[]
    for s in seeds:
        f=os.path.join(out,"json",f"{m}_seed{s}.json")
        try:
            d=json.load(open(f)); dc=max(d.get("done_count",0),1)
            su.append(d.get("success_count",0)/dc*100); co.append(d.get("collision_count",0)/dc*100)
        except: pass
    if su:
        sm=statistics.mean(su); ss=statistics.stdev(su) if len(su)>1 else 0.0
        cm=statistics.mean(co); cs=statistics.stdev(co) if len(co)>1 else 0.0
        print(f"{label.get(m,m):<26} {sm:>7.1f} +/- {ss:>4.1f}   {cm:>7.1f} +/- {cs:>4.1f}")
print("-"*74)
PY
echo ">>> done: $OUT"
