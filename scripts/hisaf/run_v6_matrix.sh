# V6 行为矩阵 (无shebang, bash 调用): v6full x Oracle场景 x 评估种子, 汇总并入v5基线对照
# 用法: bash scripts/hisaf/run_v6_matrix.sh
# 覆盖: SCENARIOS="16" SEEDS="42" bash scripts/hisaf/run_v6_matrix.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

CKPT_v6full="outputs/paper_results/v6_full_seed42/checkpoints/agent_320000_final.pt"
[ -f "$CKPT_v6full" ] || { echo "[ABORT] v6full ckpt缺失: $CKPT_v6full"; exit 1; }

SCENARIOS="${SCENARIOS:-16 17 18}"
SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
TARGET_EP="${TARGET_EP:-3000}"
SPEED_MIN="${SPEED_MIN:-0.90}"
SPEED_MAX="${SPEED_MAX:-1.90}"
ACTION_HOLD="${ACTION_HOLD:-1}"
V5DIR="${V5DIR:-outputs/v5_eval/matrix_20260825_173608}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/v6_eval/matrix_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"
echo "[OUT] $OUT scn=[$SCENARIOS] speed=$SPEED_MIN-$SPEED_MAX hold=$ACTION_HOLD v5ref=$V5DIR"

task_of () { case "$1" in
  16) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomOracle-Direct-v0";;
  17) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandomOracle-Direct-v0";;
  18) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandomOracle-Direct-v0";;
esac; }

set_v6_env () {
  unset HISAF_MODEL_USE_FUTURE_ROLLOUT HISAF_MODEL_FUTURE_STEPS 2>/dev/null || true
  unset HISAF_MODEL_USE_VELOCITY_TOKEN HISAF_MODEL_VELOCITY_FUSION 2>/dev/null || true
  unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER HISAF_MODEL_ROLLOUT_MULTITOKEN 2>/dev/null || true
  unset HISAF_PROBE_ROLLOUT HISAF_PROBE_EGO_DECOUPLE HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_MODEL_TYPE=v6_full HISAF_V5_DETACH_ROLLOUT=0
  export HISAF_V6_TOKEN_SOURCE="${TOKEN_SOURCE:-learned}"
  export HISAF_ROLLOUT_INTERVAL_STEPS=10
  export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  export HISAF_BEV_XMIN=-2.0 HISAF_BEV_XMAX=2.0 HISAF_BEV_YMIN=-2.0 HISAF_BEV_YMAX=2.0
  export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
}

for seed in $SEEDS; do
  for scn in $SCENARIOS; do
    json="$OUT/json/v6full_scn${scn}_seed${seed}.json"
    log="$OUT/logs/v6full_scn${scn}_seed${seed}.log"
    [ -f "$json" ] && { echo "  skip v6full scn$scn seed$seed"; continue; }
    echo "  run v6full scn$scn seed$seed ..."
    (
      set_v6_env
      export HISAF_EVAL_SCENARIO=$scn
      "${HISAF_PY}" scripts/skrl/eval_bevsup.py --task "$(task_of "$scn")" --num_envs "$NUM_ENVS" --checkpoint "$CKPT_v6full" --steps "$STEPS" --action_hold "$ACTION_HOLD" --seed "$seed" --target_episodes "$TARGET_EP" --output_json "$json" env.force_scenario=$scn env.dynamic_obstacle_min_speed="$SPEED_MIN" env.dynamic_obstacle_max_speed="$SPEED_MAX" env.distractor_enabled=true
    ) > "$log" 2>&1 || echo "  [WARN] failed scn$scn seed$seed (see $log)"
  done
done

"${HISAF_PY}" - "$OUT" "$V5DIR" "$SEEDS" "$SCENARIOS" "$SPEED_MIN" "$SPEED_MAX" "$ACTION_HOLD" << 'PY'
import json, os, sys, statistics
out, v5dir = sys.argv[1], sys.argv[2]
seeds = sys.argv[3].split(); scns = sys.argv[4].split()
smin, smax, hold = sys.argv[5], sys.argv[6], sys.argv[7]
rows = [("V6-full(oracle+R9K)", out, "v6full"),
        ("V5-full(learned0.1s)", v5dir, "v5full"),
        ("V5-noroll(反应式)", v5dir, "v5noroll")]
sname = {"16": "scn16 斜向(分布内)", "17": "scn17 迎面(运动轴OOD)", "18": "scn18 弧线(动力学OOD)"}
def agg(root, key, scn):
    cols = {"success": [], "collision": [], "oor": [], "fall": [], "timeout": [], "el": []}
    for s in seeds:
        f = os.path.join(root, "json", f"{key}_scn{scn}_seed{s}.json")
        try:
            d = json.load(open(f)); dc = max(d.get("done_count", 0), 1)
            cols["success"].append(d.get("success_count", 0) / dc * 100)
            cols["collision"].append(d.get("collision_count", 0) / dc * 100)
            cols["oor"].append(d.get("out_of_road_count", 0) / dc * 100)
            cols["fall"].append(d.get("fall_count", 0) / dc * 100)
            cols["timeout"].append(d.get("timeout_count", 0) / dc * 100)
            cols["el"].append(d.get("steps", 0) * d.get("num_envs", 0) / dc)
        except Exception:
            pass
    return cols
for scn in scns:
    print("\n" + "=" * 100)
    print(f"  {sname.get(scn, scn)}  [seeds={','.join(seeds)}, speed {smin}-{smax}, hold={hold}]")
    print("=" * 100)
    print(f"{'model':<22} {'succ%':>12} {'coll%':>12} {'OOR%':>10} {'fall%':>9} {'tmo%':>8} {'allfail%':>9} {'ep':>5}")
    print("-" * 100)
    for label, root, key in rows:
        c = agg(root, key, scn)
        if len(c["success"]) == 0:
            print(f"{label:<22} (无数据)")
            continue
        m = {k: statistics.mean(v) for k, v in c.items()}
        sd = statistics.stdev(c["collision"]) if len(c["collision"]) > 1 else 0.0
        ss = statistics.stdev(c["success"]) if len(c["success"]) > 1 else 0.0
        af = m["collision"] + m["oor"] + m["fall"]
        print(f"{label:<22} {m['success']:>6.1f}+/-{ss:>4.1f} {m['collision']:>6.1f}+/-{sd:>4.1f} {m['oor']:>9.1f} {m['fall']:>8.1f} {m['timeout']:>7.1f} {af:>8.1f} {m['el']:>5.0f}")
    print("-" * 100)
PY
echo ">>> done: $OUT"
