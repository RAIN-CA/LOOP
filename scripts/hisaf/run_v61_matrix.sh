# V6.1 行为矩阵 (无shebang, bash 调用): v61full x Oracle场景 x 评估种子, 四方对照汇总
# 用法: bash scripts/hisaf/run_v61_matrix.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

CKPT_v61="outputs/paper_results/v61_full_seed42/checkpoints/agent_320000_final.pt"
[ -f "$CKPT_v61" ] || { echo "[ABORT] v61 ckpt缺失: $CKPT_v61"; exit 1; }

SCENARIOS="${SCENARIOS:-16 17 18}"
SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
TARGET_EP="${TARGET_EP:-3000}"
SPEED_MIN="${SPEED_MIN:-0.90}"
SPEED_MAX="${SPEED_MAX:-1.90}"
ACTION_HOLD="${ACTION_HOLD:-1}"
V5DIR="${V5DIR:-outputs/v5_eval/matrix_20260825_173608}"
V6DIR="${V6DIR:-$(ls -1dt outputs/v6_eval/matrix_* 2>/dev/null | head -1)}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/v6_eval/v61_matrix_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"
echo "[OUT] $OUT scn=[$SCENARIOS] v6ref=$V6DIR v5ref=$V5DIR"

task_of () { case "$1" in
  16) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16DiagonalRandomOracle-Direct-v0";;
  17) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17HeadonRandomOracle-Direct-v0";;
  18) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18CurveRandomOracle-Direct-v0";;
esac; }

set_v61_env () {
  unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK 2>/dev/null || true
  unset HISAF_PROBE_ROLLOUT HISAF_VELPROBE HISAF_FIGURE_CAM HISAF_PROBE_PRED_FROM_TAIL 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_MODEL_TYPE=v61_full HISAF_V5_DETACH_ROLLOUT=0
  export HISAF_V6_TOKEN_SOURCE="${TOKEN_SOURCE:-learned}"
  export HISAF_ROLLOUT_INTERVAL_STEPS=10 HISAF_V61_FLOW_GRID=8 HISAF_V61_MAX_DISP=2.5
  export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  export HISAF_BEV_XMIN=-2.0 HISAF_BEV_XMAX=2.0 HISAF_BEV_YMIN=-2.0 HISAF_BEV_YMAX=2.0
  export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
}

for seed in $SEEDS; do
  for scn in $SCENARIOS; do
    json="$OUT/json/v61full_scn${scn}_seed${seed}.json"
    log="$OUT/logs/v61full_scn${scn}_seed${seed}.log"
    [ -f "$json" ] && { echo "  skip v61full scn$scn seed$seed"; continue; }
    echo "  run v61full scn$scn seed$seed ..."
    (
      set_v61_env
      export HISAF_EVAL_SCENARIO=$scn
      "${HISAF_PY}" scripts/skrl/eval_bevsup.py --task "$(task_of "$scn")" --num_envs "$NUM_ENVS" --checkpoint "$CKPT_v61" --steps "$STEPS" --action_hold "$ACTION_HOLD" --seed "$seed" --target_episodes "$TARGET_EP" --output_json "$json" env.force_scenario=$scn env.dynamic_obstacle_min_speed="$SPEED_MIN" env.dynamic_obstacle_max_speed="$SPEED_MAX" env.distractor_enabled=true
    ) > "$log" 2>&1 || echo "  [WARN] failed scn$scn seed$seed (see $log)"
  done
done

"${HISAF_PY}" - "$OUT" "$V6DIR" "$V5DIR" "$SEEDS" "$SCENARIOS" << 'PY'
import json, os, sys, statistics
out, v6dir, v5dir = sys.argv[1], sys.argv[2], sys.argv[3]
seeds = sys.argv[4].split(); scns = sys.argv[5].split()
rows = [("V6.1(advection)", out, "v61full"),
        ("V6-full(MLP头)", v6dir, "v6full"),
        ("V5-full", v5dir, "v5full"),
        ("V5-noroll(反应式)", v5dir, "v5noroll")]
sname = {"16": "scn16 斜向(分布内)", "17": "scn17 迎面(运动轴OOD)", "18": "scn18 弧线(动力学OOD)"}
def agg(root, key, scn):
    c = {"su": [], "co": [], "oo": [], "fa": [], "tm": []}
    for s in seeds:
        f = os.path.join(root, "json", f"{key}_scn{scn}_seed{s}.json")
        try:
            d = json.load(open(f)); dc = max(d.get("done_count", 0), 1)
            c["su"].append(d.get("success_count", 0)/dc*100); c["co"].append(d.get("collision_count", 0)/dc*100)
            c["oo"].append(d.get("out_of_road_count", 0)/dc*100); c["fa"].append(d.get("fall_count", 0)/dc*100)
            c["tm"].append(d.get("timeout_count", 0)/dc*100)
        except Exception:
            pass
    return c
for scn in scns:
    print("\n" + "=" * 96)
    print(f"  {sname.get(scn, scn)}  [seeds={','.join(seeds)}]")
    print("=" * 96)
    print(f"{'model':<20} {'succ%':>12} {'coll%':>12} {'OOR%':>7} {'fall%':>7} {'tmo%':>7} {'allfail%':>9}")
    print("-" * 96)
    for label, root, key in rows:
        c = agg(root, key, scn)
        if not c["su"]:
            print(f"{label:<20} (无数据: {root})"); continue
        m = {k: statistics.mean(v) for k, v in c.items()}
        ss = statistics.stdev(c["su"]) if len(c["su"]) > 1 else 0.0
        sc = statistics.stdev(c["co"]) if len(c["co"]) > 1 else 0.0
        af = m["co"] + m["oo"] + m["fa"]
        print(f"{label:<20} {m['su']:>6.1f}+/-{ss:>4.1f} {m['co']:>6.1f}+/-{sc:>4.1f} {m['oo']:>6.1f} {m['fa']:>6.1f} {m['tm']:>6.1f} {af:>8.1f}")
    print("-" * 96)
PY
echo ">>> done: $OUT"
