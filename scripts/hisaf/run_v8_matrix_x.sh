# [generated variant of run_v8_matrix.sh, 2026-09-02] + EXTRA_HYDRA (appended hydra overrides) + TAG (output name)
# 例: MODEL=v8full TAG=vx0.8 EXTRA_HYDRA="env.max_command_vx=0.8" bash scripts/hisaf/run_v8_matrix_x.sh
# V8 行为矩阵 (无shebang, bash 调用): 模型 x V8 Oracle 场景 x 评估种子, 与 V6.1/V6 对照汇总
# 用法: bash scripts/hisaf/run_v8_matrix.sh
# 覆盖: MODEL=v8godview SCENARIOS="17" SEEDS="42" bash scripts/hisaf/run_v8_matrix.sh
# 注意: V6.1/V6 参照行来自它们各自(+-2m)的矩阵目录, 场景动力学相同但感知窗口不同, 表中要标注。
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

MODEL="${MODEL:-v8full}"            # v8full | v8godview | v8noroll | v8norisk
SEED_TRAIN="${SEED_TRAIN:-42}"
case "$MODEL" in
  v8full)    CKPT="outputs/paper_results/v8_full_seed${SEED_TRAIN}/checkpoints/agent_320000_final.pt"; MT=v8_full;   TS=learned; TASKFAM=OracleV8 ;;
  v8godview) CKPT="outputs/paper_results/v8_godview_seed${SEED_TRAIN}/checkpoints/agent_320000_final.pt"; MT=v8_full; TS=learned; TASKFAM=OracleV8Godview ;;
  v8norisk)  CKPT="outputs/paper_results/v8_norisk_seed${SEED_TRAIN}/checkpoints/agent_320000_final.pt"; MT=v8_full; TS=zero;    TASKFAM=OracleV8 ;;
  v8noroll)  CKPT="outputs/paper_results/v8_noroll_seed${SEED_TRAIN}/checkpoints/agent_320000_final.pt"; MT=v8_noroll; TS=learned; TASKFAM=OracleV8 ;;
  *) echo "[ABORT] 未知 MODEL=$MODEL"; exit 1 ;;
esac
CKPT="${CKPT_OVERRIDE:-$CKPT}"
[ -f "$CKPT" ] || { echo "[ABORT] ckpt缺失: $CKPT"; exit 1; }

SCENARIOS="${SCENARIOS:-16 17 18}"
SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
TARGET_EP="${TARGET_EP:-3000}"
SPEED_MIN="${SPEED_MIN:-0.90}"
SPEED_MAX="${SPEED_MAX:-1.90}"
ACTION_HOLD="${ACTION_HOLD:-1}"
V61DIR="${V61DIR:-$(ls -1dt outputs/v6_eval/v61_matrix_* 2>/dev/null | head -1)}"
V6DIR="${V6DIR:-$(ls -1dt outputs/v6_eval/matrix_* 2>/dev/null | head -1)}"
STAMP="$(date +%Y%m%d_%H%M%S)"
TAG="${TAG:-x}"
EXTRA_HYDRA="${EXTRA_HYDRA:-}"
OUT_ROOT="${OUT_ROOT:-outputs/v8_eval}"
OUT="${OUT:-${OUT_ROOT}/${MODEL}_${TAG}_matrix_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"
echo "[X] TAG=$TAG taskfam=$TASKFAM entry=${EVAL_ENTRY:-scripts/skrl/eval_bevsup.py} EXTRA_HYDRA=[$EXTRA_HYDRA] ACTION_HOLD=$ACTION_HOLD HISAF_EVAL_ACTION_DELAY=${HISAF_EVAL_ACTION_DELAY:-0}"
echo "[OUT] $OUT model=$MODEL ckpt=$CKPT scn=[$SCENARIOS] seeds=[$SEEDS] v61ref=$V61DIR v6ref=$V6DIR"

TASKFAM="${TASKFAM}${TASKFAM_SUFFIX:-}"   # e.g. TASKFAM_SUFFIX=Sync (needs EVAL_ENTRY=scripts/skrl/eval_baseline.py)
EVAL_ENTRY="${EVAL_ENTRY:-scripts/skrl/eval_bevsup.py}"
task_of () { case "$1" in
  16) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16${TASKFAM}-Direct-v0";;
  17) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17${TASKFAM}-Direct-v0";;
  18) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18${TASKFAM}-Direct-v0";;
  9)  echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn9${TASKFAM}-Direct-v0";;
  10) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn10${TASKFAM}-Direct-v0";;
  20) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn20${TASKFAM}-Direct-v0";;
  19) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn19${TASKFAM}-Direct-v0";;
esac; }

set_v8_env () {
  export PYTHONUNBUFFERED=1
  _FC_ORACLE="${HISAF_EVAL_ORACLE_HOOK:-0}"
  unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK 2>/dev/null || true
  if [ "${HISAF_FORECAST_PROBE:-0}" = "1" ]; then export HISAF_EVAL_ORACLE_HOOK="$_FC_ORACLE"; fi
  unset HISAF_PROBE_ROLLOUT HISAF_VELPROBE HISAF_FIGURE_CAM HISAF_PROBE_PRED_FROM_TAIL 2>/dev/null || true
  unset HISAF_V8_SCAN_CHECK HISAF_V8_DUMP_DIR 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_MODEL_TYPE="$MT" HISAF_V5_DETACH_ROLLOUT=0
  export HISAF_V6_TOKEN_SOURCE="${TOKEN_SOURCE:-$TS}"
  export HISAF_ROLLOUT_INTERVAL_STEPS=10 HISAF_V61_FLOW_GRID=16 HISAF_V61_MAX_DISP=2.5
  export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  export HISAF_BEV_XMIN=-4.0 HISAF_BEV_XMAX=4.0 HISAF_BEV_YMIN=-4.0 HISAF_BEV_YMAX=4.0
  export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
}

for seed in $SEEDS; do
  for scn in $SCENARIOS; do
    json="$OUT/json/${MODEL}_scn${scn}_seed${seed}.json"
    log="$OUT/logs/${MODEL}_scn${scn}_seed${seed}.log"
    [ -f "$json" ] && { echo "  skip $MODEL scn$scn seed$seed"; continue; }
    echo "  run $MODEL scn$scn seed$seed ..."
    (
      set_v8_env
      export HISAF_EVAL_SCENARIO=$scn
      "${HISAF_PY}" "$EVAL_ENTRY" --task "$(task_of "$scn")" --num_envs "$NUM_ENVS" --checkpoint "$CKPT" --steps "$STEPS" --action_hold "$ACTION_HOLD" --seed "$seed" --target_episodes "$TARGET_EP" --output_json "$json" env.force_scenario=$scn env.dynamic_obstacle_min_speed="$SPEED_MIN" env.dynamic_obstacle_max_speed="$SPEED_MAX" env.distractor_enabled=true $EXTRA_HYDRA
    ) > "$log" 2>&1 || echo "  [WARN] failed scn$scn seed$seed (see $log)"
  done
done

"${HISAF_PY}" - "$OUT" "$MODEL" "$V61DIR" "$V6DIR" "$SEEDS" "$SCENARIOS" << 'PY'
import json, os, sys, statistics
out, model, v61dir, v6dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
seeds = sys.argv[5].split(); scns = sys.argv[6].split()
rows = [(f"V8 {model} (lidar,+-4m)" if model != "v8godview" else "V8 godview (+-4m)", out, model),
        ("V6.1 (godview,+-2m)", v61dir, "v61full"),
        ("V6-full (godview,+-2m)", v6dir, "v6full")]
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
    print("\n" + "=" * 100)
    print(f"  {sname.get(scn, scn)}  [seeds={','.join(seeds)}]  (V6.1/V6 rows: their own +-2m matrices)")
    print("=" * 100)
    print(f"{'model':<26} {'succ%':>12} {'coll%':>12} {'OOR%':>7} {'fall%':>7} {'tmo%':>7} {'allfail%':>9}")
    print("-" * 100)
    for label, root, key in rows:
        c = agg(root, key, scn)
        if not c["su"]:
            print(f"{label:<26} (无数据: {root})"); continue
        m = {k: statistics.mean(v) for k, v in c.items()}
        ss = statistics.stdev(c["su"]) if len(c["su"]) > 1 else 0.0
        sc = statistics.stdev(c["co"]) if len(c["co"]) > 1 else 0.0
        af = m["co"] + m["oo"] + m["fa"]
        print(f"{label:<26} {m['su']:>6.1f}+/-{ss:>4.1f} {m['co']:>6.1f}+/-{sc:>4.1f} {m['oo']:>6.1f} {m['fa']:>6.1f} {m['tm']:>6.1f} {af:>8.1f}")
    print("-" * 100)
PY
echo ">>> done: $OUT"
