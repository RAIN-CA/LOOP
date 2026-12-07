# V5 行为矩阵 (无shebang, bash 调用): v5full/v5noroll x Pose场景 x 评估种子
# 用法: bash scripts/hisaf/run_v5_matrix.sh
# 覆盖: MODELS="v5full" SCENARIOS="16" SEEDS="42" bash scripts/hisaf/run_v5_matrix.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

CKPT_v5full="outputs/paper_results/v5_full_seed42/checkpoints/agent_320000_final.pt"
CKPT_v5noroll="outputs/paper_results/v5_noroll_seed42/checkpoints/agent_320000_final.pt"

MODELS="${MODELS:-v5full v5noroll}"
SCENARIOS="${SCENARIOS:-16 17 18}"
SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
TARGET_EP="${TARGET_EP:-3000}"
SPEED_MIN="${SPEED_MIN:-0.90}"
SPEED_MAX="${SPEED_MAX:-1.90}"
ACTION_HOLD="${ACTION_HOLD:-1}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/v5_eval/matrix_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"
echo "[OUT] $OUT models=[$MODELS] scn=[$SCENARIOS] speed=$SPEED_MIN-$SPEED_MAX hold=$ACTION_HOLD"

ckpt_of () { case "$1" in v5full) echo "$CKPT_v5full";; v5noroll) echo "$CKPT_v5noroll";; esac; }
task_of () { case "$1" in
  16) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomPose-Direct-v0";;
  17) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandomPose-Direct-v0";;
  18) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandomPose-Direct-v0";;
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
  unset HISAF_PROBE_ROLLOUT HISAF_PROBE_EGO_DECOUPLE HISAF_BEV_SUP 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  case "$1" in
    v5full)   export HISAF_MODEL_TYPE=v5_full HISAF_V5_DETACH_ROLLOUT=0 ;;
    v5noroll) export HISAF_MODEL_TYPE=v5_noroll ;;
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
        "${HISAF_PY}" scripts/skrl/eval_bevsup.py --task "$(task_of "$scn")" --num_envs "$NUM_ENVS" --checkpoint "$(ckpt_of "$m")" --steps "$STEPS" --action_hold "$ACTION_HOLD" --seed "$seed" --target_episodes "$TARGET_EP" --output_json "$json" env.force_scenario=$scn env.dynamic_obstacle_min_speed="$SPEED_MIN" env.dynamic_obstacle_max_speed="$SPEED_MAX" env.distractor_enabled=true
      ) > "$log" 2>&1 || echo "  [WARN] failed $m scn$scn seed$seed (see $log)"
    done
  done
done

"${HISAF_PY}" - "$OUT" "$SEEDS" "$MODELS" "$SCENARIOS" "$SPEED_MIN" "$SPEED_MAX" "$ACTION_HOLD" << 'PY'
import json, os, sys, statistics
out=sys.argv[1]; seeds=sys.argv[2].split(); models=sys.argv[3].split(); scns=sys.argv[4].split()
smin, smax, hold = sys.argv[5], sys.argv[6], sys.argv[7]
label={"v5full":"V5-full(预测落地)","v5noroll":"V5-noroll(反应式)"}
sname={"16":"scn16 斜向(分布内)","17":"scn17 迎面(运动轴OOD)","18":"scn18 弧线(动力学OOD)"}
for scn in scns:
    print("\n"+"="*72)
    print(f"  {sname.get(scn,scn)}  [seeds={','.join(seeds)}, speed {smin}-{smax}, hold={hold}]")
    print("="*72)
    print(f"{'model':<24} {'success%':>16} {'collision%':>16} {'ep_len':>8}")
    print("-"*72)
    for m in models:
        su=[]; co=[]; el=[]
        for s in seeds:
            f=os.path.join(out,"json",f"{m}_scn{scn}_seed{s}.json")
            try:
                d=json.load(open(f)); dc=max(d.get("done_count",0),1)
                su.append(d.get("success_count",0)/dc*100); co.append(d.get("collision_count",0)/dc*100)
                el.append(d.get("steps",0)*d.get("num_envs",0)/dc)
            except Exception:
                pass
        if su:
            sm=statistics.mean(su); ss=statistics.stdev(su) if len(su)>1 else 0.0
            cm=statistics.mean(co); cs=statistics.stdev(co) if len(co)>1 else 0.0
            em=statistics.mean(el) if el else 0.0
            print(f"{label.get(m,m):<24} {sm:>7.1f} +/- {ss:>4.1f}   {cm:>7.1f} +/- {cs:>4.1f} {em:>8.0f}")
    print("-"*72)
PY
echo ">>> done: $OUT"
