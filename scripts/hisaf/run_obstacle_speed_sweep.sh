#!/usr/bin/env bash
# Obstacle-speed sweep on the dynamic-crossing scenario, comparing model variants
# that differ only in the latent self-rollout (predictive component).
# Pins obstacle speed (min=max) and sweeps it, producing per-run JSON plus an
# aggregated CSV/MD summary for the "reactive dash vs predictive avoidance"
# speed-robustness figure.
#
# Usage:
#   bash scripts/hisaf/run_obstacle_speed_sweep.sh
#   SPEEDS="$(seq -f '%.2f' 0.3 0.15 2.1)" bash scripts/hisaf/run_obstacle_speed_sweep.sh   # coarser/faster
#   SEEDS="42 43 44" bash scripts/hisaf/run_obstacle_speed_sweep.sh                          # average over eval seeds
#   NUM_ENVS=512 STEPS=600 bash scripts/hisaf/run_obstacle_speed_sweep.sh                    # faster
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh
source scripts/hisaf/ckpt_lib.sh

SCENARIO="${SCENARIO:-3}"
SPEEDS="${SPEEDS:-$(seq -f '%.1f' 0.3 0.1 2.1 | tr '\n' ' ')}"
SEEDS="${SEEDS:-42 43 44}"
NUM_ENVS="${NUM_ENVS:-1024}"
STEPS="${STEPS:-800}"
RECORD_PASSING_SIDE="${RECORD_PASSING_SIDE:-0}"   # 设 1 则同时记录 passing-side
TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-outputs/eval_speed_sweep/sweep_scn${SCENARIO}_${STAMP}}"
mkdir -p "$OUT/json" "$OUT/logs" "$OUT/passing_side"

VARIANTS=(
  "full|configs/experiments/ablation_configurable_full.yaml|*ablation_configurable_full*8000*"
  "noroll|configs/experiments/ablation_no_future_rollout.yaml|*ablation_no_future_rollout*8000*"
)

run_one () {
  local variant="$1" cfg="$2" glob="$3" speed="$4" seed="$5"
  local key="$variant"; [ "$seed" != 42 ] && key="${variant}_seed${seed}"
  local ckpt; ckpt=$(resolve_ckpt "$key") || { echo "[ERR] ${variant} seed=${seed}: resolve_ckpt $key 失败"; return 0; }
  local json="$OUT/json/${variant}_speed${speed}_seed${seed}.json"
  local log="$OUT/logs/${variant}_speed${speed}_seed${seed}.log"
  local ps_json="$OUT/passing_side/${variant}_speed${speed}_seed${seed}.json"
  if [ -f "$json" ] && { [ "$RECORD_PASSING_SIDE" != 1 ] || [ -f "$ps_json" ]; }; then
    echo "  skip(exists): ${variant} v=${speed} s=${seed}"; return 0
  fi
  echo "  run: ${variant}  v=${speed}  seed=${seed}"
  (
    export EXPERIMENT_CONFIG="$cfg"
    eval "$("${HISAF_PY}" scripts/hisaf/export_experiment_config.py "$cfg" eval)"
    export HISAF_USE_TRANSFORMER_MODEL=1
    export HISAF_YAW_CONTROL_MODE="goal_heading"
    export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
    export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0
    export HISAF_EVAL_SCENARIO="$SCENARIO"
    if [ "$RECORD_PASSING_SIDE" = 1 ]; then export HISAF_RECORD_TRAJ="$ps_json"; fi
    "${HISAF_PY}" scripts/skrl/eval.py \
      --task "$TASK" --num_envs "$NUM_ENVS" --checkpoint "$ckpt" \
      --steps "$STEPS" --action_hold 1 --seed "$seed" \
      --output_json "$json" \
      env.force_scenario="$SCENARIO" \
      env.dynamic_obstacle_min_speed="$speed" \
      env.dynamic_obstacle_max_speed="$speed" \
      env.success_road_tolerance_m=0.0 \
      env.success_ignore_out_of_road=false \
      env.hard_road_tolerance_m=0.0
  ) > "$log" 2>&1 || echo "[WARN] failed: ${variant} v=${speed} s=${seed} (see $log)"
}

echo "SWEEP scenario=$SCENARIO speeds=[$SPEEDS] seeds=[$SEEDS] num_envs=$NUM_ENVS steps=$STEPS"
echo "OUT=$OUT"
for speed in $SPEEDS; do
  for seed in $SEEDS; do
    for row in "${VARIANTS[@]}"; do
      IFS='|' read -r v cfg glob <<< "$row"
      run_one "$v" "$cfg" "$glob" "$speed" "$seed"
    done
  done
done

"${HISAF_PY}" - "$OUT" << 'PY'
import json, glob, os, sys, csv, math
out = sys.argv[1]; agg = {}
for f in sorted(glob.glob(os.path.join(out,"json","*.json"))):
    base = os.path.basename(f)[:-5]
    try:
        variant, rest = base.split("_speed"); sp, sd = rest.split("_seed")
    except ValueError:
        continue
    d = json.load(open(f)); done = max(float(d.get("done_count",0)),1.0)
    succ = 100.0*float(d.get("success_count",0))/done
    coll = 100.0*float(d.get("collision_count",0))/done
    agg.setdefault((variant,float(sp)),[]).append((succ,coll))
def mean(xs): return sum(xs)/len(xs)
def std(xs):
    if len(xs)<2: return 0.0
    m=mean(xs); return math.sqrt(sum((x-m)**2 for x in xs)/(len(xs)-1))
speeds=sorted({s for (_,s) in agg}); variants=sorted({v for (v,_) in agg})
with open(os.path.join(out,"speed_sweep_summary.csv"),"w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["speed","variant","n_seeds","success_mean","success_std","collision_mean","collision_std"])
    for s in speeds:
        for v in variants:
            r=agg.get((v,s));
            if not r: continue
            su=[x[0] for x in r]; co=[x[1] for x in r]
            w.writerow([f"{s:.2f}",v,len(r),f"{mean(su):.2f}",f"{std(su):.2f}",f"{mean(co):.2f}",f"{std(co):.2f}"])
print("\n== obstacle-speed sweep (scenario %s) ==" % SCENARIO if False else "")
hdr=f"{'speed':>6} |"
for v in variants: hdr+=f" {v+' succ':>12} {v+' coll':>12} |"
print(hdr)
md=["| speed | "+" | ".join(f"{v} succ | {v} coll" for v in variants)+" |",
    "|---|"+"|".join(["---:|---:"]*len(variants))+"|"]
for s in speeds:
    line=f"{s:6.2f} |"; mdl=f"| {s:.2f} |"
    for v in variants:
        r=agg.get((v,s))
        if r:
            su=mean([x[0] for x in r]); co=mean([x[1] for x in r])
            line+=f" {su:11.2f}% {co:11.2f}% |"; mdl+=f" {su:.2f} | {co:.2f} |"
        else:
            line+=f" {'n/a':>12} {'n/a':>12} |"; mdl+=" n/a | n/a |"
    print(line); md.append(mdl)
open(os.path.join(out,"speed_sweep_summary.md"),"w").write("\n".join(md)+"\n")
print("CSV:", os.path.join(out,"speed_sweep_summary.csv"))
print("MD :", os.path.join(out,"speed_sweep_summary.md"))
PY

if [ "$RECORD_PASSING_SIDE" = 1 ]; then
"${HISAF_PY}" - "$OUT" << 'PY2'
import json, glob, os, sys, csv
out=sys.argv[1]; agg={}
for f in sorted(glob.glob(os.path.join(out,"passing_side","*.json"))):
    base=os.path.basename(f)[:-5]
    try:
        variant, rest = base.split("_speed"); sp, sd = rest.split("_seed")
    except ValueError: continue
    c=json.load(open(f)).get("counts",{})
    fb=c.get("front",0)+c.get("behind",0)
    bf=(c.get("behind",0)/fb) if fb else None
    agg.setdefault((variant,float(sp)),[]).append((bf,c.get("front",0),c.get("behind",0),c.get("failed",0),c.get("no_cross",0)))
def mean(xs): xs=[x for x in xs if x is not None]; return (sum(xs)/len(xs)) if xs else None
speeds=sorted({s for (_,s) in agg}); variants=sorted({v for (v,_) in agg})
rows=[]
for s in speeds:
    for v in variants:
        r=agg.get((v,s))
        if not r: continue
        bf=mean([x[0] for x in r])
        fr=sum(x[1] for x in r); be=sum(x[2] for x in r); fa=sum(x[3] for x in r); nc=sum(x[4] for x in r)
        rows.append([f"{s:.2f}",v,len(r),("" if bf is None else f"{100*bf:.1f}"),fr,be,fa,nc])
with open(os.path.join(out,"passing_side_summary.csv"),"w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["speed","variant","n_seeds","behind_pct_of_success","front","behind","failed","no_cross"]); w.writerows(rows)
md=["| speed | "+" | ".join(f"{v} behind%" for v in variants)+" |","|---|"+"---|"*len(variants)]
print("\n== passing-side: behind%% of successful crosses vs speed ==")
print(f"{'speed':>6} |"+"".join(f" {v+' behind%':>16} |" for v in variants))
for s in speeds:
    cells=[]; line=f"{s:6.2f} |"
    for v in variants:
        r=agg.get((v,s)); bf=mean([x[0] for x in r]) if r else None
        cell=("n/a" if bf is None else f"{100*bf:.1f}"); cells.append(cell)
        line+=f" {cell:>16} |"
    print(line); md.append(f"| {s:.2f} | "+" | ".join(cells)+" |")
open(os.path.join(out,"passing_side_summary.md"),"w").write("\n".join(md)+"\n")
print("PS CSV:", os.path.join(out,"passing_side_summary.csv"))
print("PS MD :", os.path.join(out,"passing_side_summary.md"))
PY2
fi

echo ">>> done: $OUT"
