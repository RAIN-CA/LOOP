#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

CKPT_bevsup3="outputs/paper_results/full_v3_seed42/checkpoints/agent_320000_final.pt"
CKPT_noroll3="outputs/paper_results/noroll_v3_seed42/checkpoints/agent_320000_final.pt"
CKPT_nosup3="outputs/paper_results/nosup_v3_seed42/checkpoints/agent_320000_final.pt"
CKPT_nogoal3="outputs/paper_results/nogoal_v3_seed42/checkpoints/agent_320000_final.pt"
CKPT_v4nosup="outputs/paper_results/v4_nosup_seed42/checkpoints/agent_320000_final.pt"
CKPT_v4noroll="outputs/paper_results/v4_noroll_seed42/checkpoints/agent_320000_final.pt"
CKPT_v4noattn="outputs/paper_results/v4_noattn_seed42/checkpoints/agent_320000_final.pt"
CKPT_v4full43="outputs/paper_results/v4_full_seed43/checkpoints/agent_320000_final.pt"
CKPT_v4full44="outputs/paper_results/v4_full_seed44/checkpoints/agent_320000_final.pt"
CKPT_v4noroll43="outputs/paper_results/v4_noroll_seed43/checkpoints/agent_320000_final.pt"
CKPT_v4noroll44="outputs/paper_results/v4_noroll_seed44/checkpoints/agent_320000_final.pt"

MODELS="${MODELS:-bevsup3 noroll3}"
SCENARIOS="${SCENARIOS:-16 17 18}"
SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
TARGET_EP="${TARGET_EP:-3000}"
SPEED_MIN="${SPEED_MIN:-0.90}"
SPEED_MAX="${SPEED_MAX:-1.90}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/v3_eval/matrix_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"
echo "[OUT] $OUT models=[$MODELS] scn=[$SCENARIOS] speed=$SPEED_MIN-$SPEED_MAX"

ckpt_of () { case "$1" in bevsup3) echo "$CKPT_bevsup3";; noroll3) echo "$CKPT_noroll3";; nosup3) echo "$CKPT_nosup3";; nogoal3) echo "$CKPT_nogoal3";; v4nosup) echo "$CKPT_v4nosup";; v4noroll) echo "$CKPT_v4noroll";; v4noroll43) echo "$CKPT_v4noroll43";; v4noroll44) echo "$CKPT_v4noroll44";; v4noattn) echo "$CKPT_v4noattn";; v4full43) echo "$CKPT_v4full43";; v4full44) echo "$CKPT_v4full44";; esac; }
task_of () { case "$1" in
  16) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandom-Direct-v0";;
  17) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandom-Direct-v0";;
  18) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandom-Direct-v0";;
esac; }

for m in $MODELS; do
  c="$(ckpt_of "$m")"
  [ -f "$c" ] || { echo "[ABORT] $m ckpt缺失: $c"; exit 1; }
done
echo "[OK] checkpoints齐"

set_model_env () {
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_MODEL_ROLLOUT_MULTITOKEN 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  case "$1" in
    bevsup3)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token_goalfree
      export HISAF_MODEL_ROLLOUT_MULTITOKEN=1 ;;
    nosup3)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token_goalfree
      export HISAF_MODEL_ROLLOUT_MULTITOKEN=1 ;;
    nogoal3)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_vel_token_goalfree
      export HISAF_MODEL_ROLLOUT_MULTITOKEN=1
      export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=0 ;;
    v4nosup|v4full43|v4full44)
      export HISAF_MODEL_TYPE=v4_full ;;
    v4noroll|v4noroll43|v4noroll44)
      export HISAF_MODEL_TYPE=v4_noroll ;;
    v4noattn)
      export HISAF_MODEL_TYPE=v4_noattn ;;
    noroll3)
      export HISAF_MODEL_TYPE=temporal_predictive_lstm_configurable
      export HISAF_MODEL_USE_FUTURE_ROLLOUT=0 HISAF_MODEL_FUTURE_STEPS=0
      export HISAF_MODEL_USE_VELOCITY_TOKEN=1 HISAF_MODEL_VELOCITY_FUSION=add
      export HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER=1 ;;
  esac
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
}

for seed in $SEEDS; do
  for scn in $SCENARIOS; do
    for m in $MODELS; do
      json="$OUT/json/${m}_scn${scn}_seed${seed}.json"
      log="$OUT/logs/${m}_scn${scn}_seed${seed}.log"
      [ -f "$json" ] && { echo "  skip $m scn$scn seed$seed"; continue; }
      echo "  run $m scn$scn seed$seed ..."
      (
        set_model_env "$m"
        export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
        export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
        export HISAF_EVAL_SCENARIO=$scn
        unset HISAF_PROBE_ROLLOUT HISAF_BEV_SUP 2>/dev/null || true
        "${HISAF_PY}" scripts/skrl/eval_bevsup.py \
          --task "$(task_of "$scn")" --num_envs "$NUM_ENVS" --checkpoint "$(ckpt_of "$m")" \
          --steps "$STEPS" --action_hold 1 --seed "$seed" \
          --target_episodes "$TARGET_EP" \
          --output_json "$json" \
          env.force_scenario=$scn \
          env.dynamic_obstacle_min_speed="$SPEED_MIN" \
          env.dynamic_obstacle_max_speed="$SPEED_MAX" \
          env.distractor_enabled=true
      ) > "$log" 2>&1 || echo "  [WARN] failed $m scn$scn seed$seed (see $log)"
    done
  done
done

"${HISAF_PY}" - "$OUT" "$SEEDS" "$MODELS" "$SCENARIOS" "$SPEED_MIN" "$SPEED_MAX" << 'PY'
import json, os, sys, statistics
out=sys.argv[1]; seeds=sys.argv[2].split(); models=sys.argv[3].split(); scns=sys.argv[4].split()
smin, smax = sys.argv[5], sys.argv[6]
label={"nogoal3":"V4-full(s42)","v4full43":"V4-full(s43)","v4full44":"V4-full(s44)","v4nosup":"V4-nosup(无监督)","v4noroll":"V4-noroll(s42)","v4noroll43":"V4-noroll(s43)","v4noroll44":"V4-noroll(s44)","v4noattn":"V4-noattn(均值池化)","bevsup3":"V4-goalseeded(读出消融)","nosup3":"V4gs-nosup(因子0,1)","noroll3":"legacy-noroll(goal-attn)"}
sname={"16":"scn16 斜向(分布内)","17":"scn17 迎面(运动轴OOD)","18":"scn18 弧线(动力学OOD)"}
for scn in scns:
    print("\n"+"="*72)
    print(f"  {sname.get(scn,scn)}  [FINAL ckpt, seeds={','.join(seeds)}, speed {smin}-{smax}]")
    print("="*72)
    print(f"{'model':<24} {'success%':>16} {'collision%':>16}")
    print("-"*72)
    for m in models:
        su=[]; co=[]
        for s in seeds:
            f=os.path.join(out,"json",f"{m}_scn{scn}_seed{s}.json")
            try:
                d=json.load(open(f)); dc=max(d.get("done_count",0),1)
                su.append(d.get("success_count",0)/dc*100); co.append(d.get("collision_count",0)/dc*100)
            except: pass
        if su:
            sm=statistics.mean(su); ss=statistics.stdev(su) if len(su)>1 else 0.0
            cm=statistics.mean(co); cs=statistics.stdev(co) if len(co)>1 else 0.0
            print(f"{label.get(m,m):<24} {sm:>7.1f} +/- {ss:>4.1f}   {cm:>7.1f} +/- {cs:>4.1f}")
    print("-"*72)
PY
echo ">>> done: $OUT"
