#!/usr/bin/env bash
# OOD安全 vs 训练进度: 3模型 x 4checkpoint x 场景16 (单seed42, 1500ep)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

L="logs/skrl/hisaf_go2_avoidance_direct"
RUN_bevsup="$L/2026-08-19_21-39-41_ppo_torch"
RUN_noroll="$L/2026-08-17_04-26-15_ppo_torch_ablation_no_future_rollout_v2_seed42"
RUN_joint="$L/2026-08-18_15-39-52_ppo_torch_ablation_no_velocity_token_no_future_rollout_v2_seed42"

MODELS="${MODELS:-bevsup noroll joint}"
CKPT_STEPS="${CKPT_STEPS:-64000 128000 224000 320000}"
SEED="${SEED:-42}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
TARGET_EP="${TARGET_EP:-1500}"
SPEED_MIN="${SPEED_MIN:-0.30}"; SPEED_MAX="${SPEED_MAX:-1.20}"
TASK="Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandom-Direct-v0"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/scn16_eval/trajectory_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"
echo "[OUT] $OUT"

run_of () { case "$1" in bevsup) echo "$RUN_bevsup";; noroll) echo "$RUN_noroll";; joint) echo "$RUN_joint";; esac; }

set_model_env () {
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  case "$1" in
    bevsup) export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token_goalfree ;;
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

for m in $MODELS; do
  for st in $CKPT_STEPS; do
    ckpt="$(run_of "$m")/checkpoints/agent_${st}.pt"
    json="$OUT/json/${m}_step${st}.json"
    [ -f "$ckpt" ] || { echo "  skip $m@$st (无checkpoint)"; continue; }
    [ -f "$json" ] && { echo "  skip $m@$st (已完成)"; continue; }
    echo "  run $m @ step$st ..."
    (
      set_model_env "$m"
      export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
      export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
      export HISAF_EVAL_SCENARIO=16
      unset HISAF_PROBE_ROLLOUT HISAF_BEV_SUP 2>/dev/null || true
      "${HISAF_PY}" scripts/skrl/eval_bevsup.py \
        --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$ckpt" \
        --steps "$STEPS" --action_hold 1 --seed "$SEED" \
        --target_episodes "$TARGET_EP" \
        --output_json "$json" \
        env.force_scenario=16 \
        env.dynamic_obstacle_min_speed="$SPEED_MIN" \
        env.dynamic_obstacle_max_speed="$SPEED_MAX" \
        env.distractor_enabled=true
    ) > "$OUT/logs/${m}_step${st}.log" 2>&1 || echo "  [WARN] failed $m@$st"
  done
done

"${HISAF_PY}" - "$OUT" "$MODELS" "$CKPT_STEPS" << 'PY'
import json, os, sys
out=sys.argv[1]; models=sys.argv[2].split(); steps=sys.argv[3].split()
print("\n场景16 碰撞率% (行=模型, 列=训练step; 括号=success%)")
hdr = "model".ljust(9) + "".join(f"{('it'+str(int(s)//32)):>16}" for s in steps)
print(hdr); print("-"*len(hdr))
for m in models:
    row=m.ljust(9)
    for s in steps:
        f=os.path.join(out,"json",f"{m}_step{s}.json")
        try:
            d=json.load(open(f)); dc=max(d.get("done_count",0),1)
            row += f"{d.get('collision_count',0)/dc*100:6.1f}({d.get('success_count',0)/dc*100:4.1f})".rjust(16)
        except: row += "  -".rjust(16)
    print(row)
PY
echo ">>> done: $OUT"
