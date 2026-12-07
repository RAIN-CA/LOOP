#!/usr/bin/env bash
# 一次跑完两个多种子实验(数据源=key_checkpoints.csv,断点续跑,报告可覆盖):
#   实验1 基础消融: 每个 key × group(original 1-8 / transfer 11-14)跑 eval,按 base 模型跨训练种子聚合 mean±std
#   实验2 速度扫描: 每个 key 在动态穿越场景扫障碍物速度,按 base 模型跨种子聚合
# 全部 num_envs=1024。可用 env 覆盖: KEYS / SUITE_GROUPS / SCENARIOS / SPEEDS / NUM_ENVS / EVAL_STEPS
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh
source scripts/hisaf/ckpt_lib.sh

NUM_ENVS="${NUM_ENVS:-1024}"
EVAL_STEPS="${EVAL_STEPS:-1000}"
SCENARIOS="${SCENARIOS:-1,2,3,4,5,6,7,8}"          # original 组场景
SUITE_GROUPS="${SUITE_GROUPS:-original transfer}"  # 注意:不能叫 GROUPS(bash 内置)
EVAL_SEED="${EVAL_SEED:-42}"                        # 固定评估种子,使差异只来自训练种子
SPEEDS="${SPEEDS:-$(seq -f '%.1f' 0.3 0.1 2.1 | tr '\n' ' ')}"
SWEEP_SCENARIO="${SWEEP_SCENARIO:-3}"
SWEEP_STEPS="${SWEEP_STEPS:-800}"
SWEEP_TASK="${SWEEP_TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0}"
MF="configs/eval/key_checkpoints.csv"
ROOT_OUT="outputs/multiseed_suite"
P1="$ROOT_OUT/base_ablation"; P2="$ROOT_OUT/speed_sweep"
mkdir -p "$P1/logs" "$P2/json" "$P2/logs"

mapfile -t ROWS < <(tail -n +2 "$MF" | tr -d '\r')
KEYS_FILTER="${KEYS:-}"

want() { [ -z "$KEYS_FILTER" ] && return 0; for k in $KEYS_FILTER; do [ "$k" = "$1" ] && return 0; done; return 1; }

group_task() { case "$1" in
  original) echo "Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0" ;;
  transfer) echo "Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0" ;;
  *) echo "" ;; esac; }
group_scen() { case "$1" in
  original) echo "$SCENARIOS" ;;
  transfer) echo "11,12,13,14" ;;
  *) echo "" ;; esac; }

echo "=================== 计划 ==================="
SEL=0; for row in "${ROWS[@]}"; do IFS=, read -r key _ _ _ _ _ _ <<< "$row"; want "$key" && SEL=$((SEL+1)); done
echo "manifest 清单共 ${#ROWS[@]} 个 key;本次实际将跑 ${SEL} 个(KEYS 过滤=${KEYS:-<全部>});groups=${SUITE_GROUPS};NUM_ENVS=$NUM_ENVS"
for row in "${ROWS[@]}"; do IFS=, read -r key ckpt src mtype tcfg seed status <<< "$row"
  want "$key" && printf "  %-18s cfg=%s\n" "$key" "${tcfg:-<native $mtype>}"; done
echo "==========================================="

# ---------- 实验1: 基础消融(original + transfer 双 group) ----------
echo ""; echo "########## 实验1 基础消融 (groups=${SUITE_GROUPS}, 1024env) ##########"
NGRP=0; for _g in $SUITE_GROUPS; do NGRP=$((NGRP+1)); done
P1_TOTAL=0; for row in "${ROWS[@]}"; do IFS=, read -r key _ _ _ _ _ _ <<< "$row"; want "$key" && P1_TOTAL=$((P1_TOTAL+NGRP)); done
P1_I=0; P1_T0=$(date +%s)
echo "[实验1] 待评估任务数 (key×group): $P1_TOTAL"
for grp in $SUITE_GROUPS; do
  g_task="$(group_task "$grp")"; g_scen="$(group_scen "$grp")"
  if [ -z "$g_task" ]; then echo "[ERR] 未知 group: $grp,跳过"; continue; fi
  for row in "${ROWS[@]}"; do
    IFS=, read -r key ckpt src mtype tcfg seed status <<< "$row"
    want "$key" || continue
    ck=$(resolve_ckpt "$key") || { echo "[skip] $key 无 checkpoint"; continue; }
    out="$P1/eval/$grp/$key"
    if [ -f "$out/eval_summary.csv" ]; then echo "[skip] $grp/$key 已有结果"; continue; fi
    P1_I=$((P1_I+1)); echo "[实验1 ${P1_I}/${P1_TOTAL}] ==== $grp / $key ==== (start $(date +%H:%M:%S))"; mkdir -p "$out"
    if [ -n "$tcfg" ]; then
      EXPERIMENT_CONFIG="$tcfg" CHECKPOINT="$ck" TASK="$g_task" NUM_ENVS="$NUM_ENVS" \
        EVAL_STEPS="$EVAL_STEPS" SCENARIOS="$g_scen" SEED="$EVAL_SEED" OUT_ROOT="$out" \
        bash eval.sh < /dev/null > "$P1/logs/${grp}_${key}.log" 2>&1 || echo "[WARN] $grp/$key 失败 (见 $P1/logs/${grp}_${key}.log)"
    else
      MODEL_TYPE="$mtype" CHECKPOINT="$ck" TASK="$g_task" NUM_ENVS="$NUM_ENVS" \
        EVAL_STEPS="$EVAL_STEPS" SCENARIOS="$g_scen" SEED="$EVAL_SEED" OUT_ROOT="$out" \
        bash eval.sh < /dev/null > "$P1/logs/${grp}_${key}.log" 2>&1 || echo "[WARN] $grp/$key 失败 (见 $P1/logs/${grp}_${key}.log)"
    fi
  done
done
echo "[实验1] 全部完成,用时 $(( ($(date +%s)-P1_T0)/60 )) 分钟"

echo ""; echo ">>> 聚合实验1 -> ablation_multiseed_latest.{md,csv}"
"${HISAF_PY}" - "$P1" << 'PY'
import json, glob, os, sys, csv, re, math
from collections import defaultdict
p1=sys.argv[1]
def base(k): return re.sub(r'_seed\d+$','',k)
data=defaultdict(lambda: defaultdict(list)); seeds=defaultdict(set)
for f in glob.glob(os.path.join(p1,"eval","*","*","json","scenario_*.json")):
    parts=f.split(os.sep); grp=parts[-4]; key=parts[-3]; b=base(key)
    d=json.load(open(f)); scen=str(d.get("scenario"))
    done=max(float(d.get("done_count",0)),1.0)
    data[(grp,b)][scen].append((100*float(d.get("success_count",0))/done, 100*float(d.get("collision_count",0))/done))
    seeds[(grp,b)].add(key)
def m(x): return sum(x)/len(x) if x else float('nan')
def sd(x):
    if len(x)<2: return 0.0
    a=m(x); return math.sqrt(sum((v-a)**2 for v in x)/(len(x)-1))
rows=[]
for (grp,b) in sorted(data, key=lambda gb:(gb[0],gb[1])):
    for s in sorted(data[(grp,b)], key=lambda x:int(x)):
        vals=data[(grp,b)][s]; su=[v[0] for v in vals]; co=[v[1] for v in vals]
        rows.append([grp,b,s,len(su),f"{m(su):.2f}",f"{sd(su):.2f}",f"{m(co):.2f}",f"{sd(co):.2f}"])
with open(os.path.join(p1,"..","ablation_multiseed_latest.csv"),"w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["group","model","scenario","n_seeds","success_mean","success_std","collision_mean","collision_std"]); w.writerows(rows)
with open(os.path.join(p1,"..","ablation_multiseed_latest.md"),"w") as fh:
    fh.write("# 多种子基础消融(success%% mean±std,跨训练种子)\n")
    for grp in sorted({g for (g,_) in data}):
        gmodels=sorted({b for (g,b) in data if g==grp})
        scen_g=sorted({s for (g,b) in data if g==grp for s in data[(g,b)]}, key=lambda x:int(x))
        fh.write(f"\n## group = {grp}\n\n| model | n_seeds | "+" | ".join(f"scen{s}" for s in scen_g)+" |\n")
        fh.write("|---|---|"+"---|"*len(scen_g)+"\n")
        for b in gmodels:
            cells=[]
            for s in scen_g:
                vals=data[(grp,b)].get(s,[]); su=[v[0] for v in vals]
                cells.append(f"{m(su):.1f}±{sd(su):.1f}" if su else "-")
            fh.write(f"| {b} | {len(seeds[(grp,b)])} | "+" | ".join(cells)+" |\n")
print("   [done] outputs/multiseed_suite/ablation_multiseed_latest.md")
PY

# ---------- 实验2: 速度扫描 ----------
echo ""; echo "########## 实验2 速度扫描 (场景$SWEEP_SCENARIO, 1024env) ##########"
NSP=0; for _s in $SPEEDS; do NSP=$((NSP+1)); done
P2_TOTAL=0; for row in "${ROWS[@]}"; do IFS=, read -r key _ _ _ _ _ _ <<< "$row"; want "$key" && P2_TOTAL=$((P2_TOTAL+NSP)); done
P2_I=0; P2_T0=$(date +%s)
echo "[实验2] 待评估任务数 (key×速度): $P2_TOTAL"
for row in "${ROWS[@]}"; do
  IFS=, read -r key ckpt src mtype tcfg seed status <<< "$row"
  want "$key" || continue
  ck=$(resolve_ckpt "$key") || { echo "[skip] $key 无 checkpoint"; continue; }
  for sp in $SPEEDS; do
    js="$P2/json/${key}_speed${sp}.json"
    [ -f "$js" ] && { echo "[skip] $key speed=$sp"; continue; }
    P2_I=$((P2_I+1)); echo "[实验2 ${P2_I}/${P2_TOTAL}] ---- $key speed=$sp ---- (start $(date +%H:%M:%S))"
    (
      if [ -n "$tcfg" ]; then export EXPERIMENT_CONFIG="$tcfg"; eval "$("${HISAF_PY}" scripts/hisaf/export_experiment_config.py "$tcfg" eval)";
      else export HISAF_MODEL_TYPE="$mtype"; fi
      export HISAF_USE_TRANSFORMER_MODEL=1 HISAF_YAW_CONTROL_MODE=goal_heading
      export HISAF_METRICS_ENABLE=1 HISAF_METRICS_CSV=0 HISAF_REWARD_ENV_CSV=0
      export HISAF_STRICT_LOCO_LOAD=1 HISAF_DIRECT_LOCO_CLAMP_ACTION=0 HISAF_EVAL_SCENARIO="$SWEEP_SCENARIO"
      "${HISAF_PY}" scripts/skrl/eval.py \
        --task "$SWEEP_TASK" --num_envs "$NUM_ENVS" --checkpoint "$ck" \
        --steps "$SWEEP_STEPS" --action_hold 1 --seed "$EVAL_SEED" \
        --output_json "$js" \
        env.force_scenario="$SWEEP_SCENARIO" \
        env.dynamic_obstacle_min_speed="$sp" env.dynamic_obstacle_max_speed="$sp" \
        env.success_road_tolerance_m=0.0 env.success_ignore_out_of_road=false env.hard_road_tolerance_m=0.0
    ) < /dev/null > "$P2/logs/${key}_speed${sp}.log" 2>&1 || echo "[WARN] $key speed=$sp 失败"
  done
done
echo "[实验2] 全部完成,用时 $(( ($(date +%s)-P2_T0)/60 )) 分钟"

echo ""; echo ">>> 聚合实验2 -> speed_sweep_multiseed_latest.{md,csv}"
"${HISAF_PY}" - "$P2" << 'PY'
import json, glob, os, sys, csv, re, math
from collections import defaultdict
p2=sys.argv[1]
def base(k): return re.sub(r'_seed\d+$','',k)
agg=defaultdict(lambda: defaultdict(list))
for f in glob.glob(os.path.join(p2,"json","*.json")):
    name=os.path.basename(f)[:-5]; key,sp=name.rsplit("_speed",1); b=base(key)
    d=json.load(open(f)); done=max(float(d.get("done_count",0)),1.0)
    agg[b][float(sp)].append((100*float(d.get("success_count",0))/done,100*float(d.get("collision_count",0))/done))
def m(x): return sum(x)/len(x)
def sd(x):
    if len(x)<2: return 0.0
    a=m(x); return math.sqrt(sum((v-a)**2 for v in x)/(len(x)-1))
speeds=sorted({s for b in agg for s in agg[b]}); bases=sorted(agg)
with open(os.path.join(p2,"..","speed_sweep_multiseed_latest.csv"),"w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["model","speed","n_seeds","success_mean","success_std","collision_mean","collision_std"])
    for b in bases:
        for s in speeds:
            v=agg[b].get(s,[])
            if not v: continue
            su=[x[0] for x in v]; co=[x[1] for x in v]
            w.writerow([b,f"{s:.2f}",len(su),f"{m(su):.2f}",f"{sd(su):.2f}",f"{m(co):.2f}",f"{sd(co):.2f}"])
with open(os.path.join(p2,"..","speed_sweep_multiseed_latest.md"),"w") as fh:
    fh.write("# 多种子速度扫描(success%% mean±std)\n\n| model | "+" | ".join(f"{s:.1f}" for s in speeds)+" |\n")
    fh.write("|---|"+"---|"*len(speeds)+"\n")
    for b in bases:
        cells=[(lambda v:(f"{m([x[0] for x in v]):.0f}±{sd([x[0] for x in v]):.0f}" if v else "-"))(agg[b].get(s,[])) for s in speeds]
        fh.write(f"| {b} | "+" | ".join(cells)+" |\n")
print("   [done] outputs/multiseed_suite/speed_sweep_multiseed_latest.md")
PY

echo ""; echo "======== 全部完成 ========"
echo "实验1: outputs/multiseed_suite/ablation_multiseed_latest.{md,csv}"
echo "实验2: outputs/multiseed_suite/speed_sweep_multiseed_latest.{md,csv}"
