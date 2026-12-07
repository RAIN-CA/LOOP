# 基线行为矩阵 (无shebang, bash 调用; 2026-09-02): 与 run_v8_matrix.sh 同协议/同环境变量, 只换策略来源
# 用法: MODEL=noadapter bash scripts/hisaf/run_baseline_matrix.sh      MODEL: noadapter | apf | vo | reasan | c2ray
#       c2ray = REASAN-architecture-style ray policy retrained in the HiSAF pipeline (SEED_TRAIN, default 42)
#       absray = c2ray policy + ABS-style reach-avoid safety filter (outputs/paper_results/c2_ray_seed*/ra/ra_filter.pt; HISAF_RA_EPS passthrough)
# 覆盖: MODEL=reasan HISAF_REASAN_CMD_SPEED=1.6 SCENARIOS="17" SEEDS="42" OUT=outputs/v8_eval/reasan_v16_... bash ...
# 透传: HISAF_APF_* HISAF_VO_* HISAF_REASAN_CMD_SPEED HISAF_REASAN_KP HISAF_EVAL_ACTION_DELAY (子进程自动继承)
set -uo pipefail
# (Isaac Lab 3.0: the interpreter is ${HISAF_PY} from _hisaf_bootstrap.sh; no conda env check needed)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/_hisaf_bootstrap.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."

MODEL="${MODEL:-noadapter}"
SEED_TRAIN="${SEED_TRAIN:-42}"
MT=v8_full; CKPT=none; RA_FILTER=""
case "$MODEL" in
  noadapter|apf|vo) POLICY="$MODEL";  TASKFAM=OracleV8 ;;   # same task ids as v8full -> identical environment
  reasan)           POLICY=external;  TASKFAM=REASANv2 ;;   # V8 Scn cfgs + REASAN v2 env (decision inside the env)
  c2ray)            POLICY=model;     TASKFAM=RayV8; MT=ray_mlp; CKPT="outputs/paper_results/c2_ray_seed${SEED_TRAIN}/checkpoints/agent_320000_final.pt" ;;
  absray)           POLICY=model;     TASKFAM=RayV8; MT=ray_mlp; CKPT="outputs/paper_results/c2_ray_seed${SEED_TRAIN}/checkpoints/agent_320000_final.pt"; RA_FILTER="outputs/paper_results/c2_ray_seed${SEED_TRAIN}/ra/ra_filter.pt" ;;
  *) echo "[ABORT] 未知 MODEL=$MODEL (noadapter|apf|vo|reasan|c2ray|absray)"; exit 1 ;;
esac
TASKFAM="${TASKFAM}${TASKFAM_SUFFIX:-}"   # e.g. TASKFAM_SUFFIX=Sync -> encounter-synchronised protocol (hisaf.baselines.sync_tasks)
CKPT="${CKPT_OVERRIDE:-$CKPT}"
if [ "$POLICY" = "model" ]; then test -f "$CKPT" || { echo "[ABORT] ckpt缺失: $CKPT"; exit 1; }; fi
if [ -n "$RA_FILTER" ]; then test -f "$RA_FILTER" || { echo "[ABORT] RA filter缺失: $RA_FILTER"; exit 1; }; fi

SCENARIOS="${SCENARIOS:-16 17 18}"
SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
TARGET_EP="${TARGET_EP:-3000}"
SPEED_MIN="${SPEED_MIN:-0.90}"
SPEED_MAX="${SPEED_MAX:-1.90}"
ACTION_HOLD="${ACTION_HOLD:-1}"
V8DIR="${V8DIR:-$(ls -1dt outputs/v8_eval/v8full_matrix_* 2>/dev/null | head -1)}"
STAMP="$(date +%Y%m%d_%H%M%S)"
TAG="${TAG:-}"
EXTRA_HYDRA="${EXTRA_HYDRA:-}"
OUT_ROOT="${OUT_ROOT:-outputs/v8_eval}"   # e.g. OUT_ROOT=outputs/eval_sync for the synchronised-protocol campaign
OUT="${OUT:-${OUT_ROOT}/${MODEL}${TAG:+_$TAG}_matrix_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs"
echo "[OUT] $OUT model=$MODEL policy=$POLICY taskfam=$TASKFAM model_type=$MT ckpt=$CKPT ra=[$RA_FILTER] extra=[$EXTRA_HYDRA] scn=[$SCENARIOS] seeds=[$SEEDS] v8ref=$V8DIR"
env | grep -E '^HISAF_(APF|VO|REASAN|EVAL_ACTION_DELAY|RA_EPS)' | sed 's/^/[ENV] /' || true

task_of () { echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn${1}${TASKFAM}-Direct-v0"; }

set_eval_env () {   # byte-for-byte the exports of run_v8_matrix.sh::set_v8_env (env identity) + the policy selector
  export PYTHONUNBUFFERED=1
  unset HISAF_BEV_SUP HISAF_BEV_SUP_ORACLE HISAF_EVAL_ORACLE_HOOK 2>/dev/null || true
  unset HISAF_PROBE_ROLLOUT HISAF_VELPROBE HISAF_FIGURE_CAM HISAF_PROBE_PRED_FROM_TAIL 2>/dev/null || true
  unset HISAF_V8_SCAN_CHECK HISAF_V8_DUMP_DIR 2>/dev/null || true
  export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_MODEL_GRID_SIZE=32
  export HISAF_YAW_CONTROL_MODE=goal_heading
  export HISAF_MODEL_TYPE="$MT" HISAF_V5_DETACH_ROLLOUT=0
  export HISAF_RAY_MAX_RANGE="${HISAF_RAY_MAX_RANGE:-4.0}"
  export HISAF_V6_TOKEN_SOURCE=learned
  export HISAF_ROLLOUT_INTERVAL_STEPS=10 HISAF_V61_FLOW_GRID=16 HISAF_V61_MAX_DISP=2.5
  export HISAF_V6_PROBE_VX=2.0 HISAF_V6_PROBE_VY=0.8 HISAF_V6_RISK_RADIUS=0.45
  export HISAF_BEV_XMIN=-4.0 HISAF_BEV_XMAX=4.0 HISAF_BEV_YMIN=-4.0 HISAF_BEV_YMAX=4.0
  export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
  export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
  export MODEL_TYPE="$HISAF_MODEL_TYPE"
  export HISAF_EVAL_POLICY="$POLICY"
  unset HISAF_EVAL_RA_FILTER 2>/dev/null || true
  if [ -n "$RA_FILTER" ]; then export HISAF_EVAL_RA_FILTER="$RA_FILTER"; fi
}

for seed in $SEEDS; do
  for scn in $SCENARIOS; do
    json="$OUT/json/${MODEL}_scn${scn}_seed${seed}.json"
    log="$OUT/logs/${MODEL}_scn${scn}_seed${seed}.log"
    [ -f "$json" ] && { echo "  skip $MODEL scn$scn seed$seed"; continue; }
    echo "  run $MODEL scn$scn seed$seed ..."
    (
      set_eval_env
      export HISAF_EVAL_SCENARIO=$scn
      "${HISAF_PY}" scripts/skrl/eval_baseline.py --task "$(task_of "$scn")" --num_envs "$NUM_ENVS" --checkpoint "$CKPT" --steps "$STEPS" --action_hold "$ACTION_HOLD" --seed "$seed" --target_episodes "$TARGET_EP" --output_json "$json" env.force_scenario=$scn env.dynamic_obstacle_min_speed="$SPEED_MIN" env.dynamic_obstacle_max_speed="$SPEED_MAX" env.distractor_enabled=true $EXTRA_HYDRA
    ) > "$log" 2>&1 || echo "  [WARN] failed scn$scn seed$seed (see $log)"
  done
done

"${HISAF_PY}" - "$OUT" "$MODEL" "$V8DIR" "$SEEDS" "$SCENARIOS" << 'PY'
import json, os, sys, statistics
out, model, v8dir = sys.argv[1], sys.argv[2], sys.argv[3]
seeds = sys.argv[4].split(); scns = sys.argv[5].split()
rows = [(f"{model} (this run)", out, model), ("v8full (lidar,+-4m)", v8dir, "v8full")]
sname = {"16": "scn16 diagonal (in-dist)", "17": "scn17 head-on (OOD)", "18": "scn18 curved (OOD)"}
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
    print("\n" + "=" * 100 + f"\n  {sname.get(scn, scn)}  [seeds={','.join(seeds)}]\n" + "=" * 100)
    print(f"{'model':<26} {'succ%':>12} {'coll%':>12} {'OOR%':>7} {'fall%':>7} {'tmo%':>7} {'allfail%':>9}")
    for label, root, key in rows:
        c = agg(root, key, scn)
        if not c["su"]:
            print(f"{label:<26} (no data: {root})"); continue
        m = {k: statistics.mean(v) for k, v in c.items()}
        ss = statistics.stdev(c["su"]) if len(c["su"]) > 1 else 0.0
        sc = statistics.stdev(c["co"]) if len(c["co"]) > 1 else 0.0
        print(f"{label:<26} {m['su']:>6.1f}+/-{ss:>4.1f} {m['co']:>6.1f}+/-{sc:>4.1f} {m['oo']:>6.1f} {m['fa']:>6.1f} {m['tm']:>6.1f} {m['co']+m['oo']+m['fa']:>8.1f}")
PY
echo ">>> done: $OUT"
