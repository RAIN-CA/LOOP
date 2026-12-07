#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/scripts/hisaf/_hisaf_bootstrap.sh

MODE="${1:-full}"

BASE_CKPT_DEFAULT="logs/skrl/hisaf_go2_avoidance_direct/2026-07-03_02-55-01_ppo_torch_velhist_predictive_lstm_vel_token_1to8_balanced_8000iter_2048env/checkpoints/best_agent.pt"
STAGEB_CKPT_DEFAULT="logs/skrl/hisaf_go2_avoidance_direct/2026-07-06_15-44-49_ppo_torch_stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt"

if [ ! -f "$STAGEB_CKPT_DEFAULT" ]; then
  STAGEB_CKPT_DEFAULT="$(find logs/skrl/hisaf_go2_avoidance_direct -maxdepth 2 \
    -path "*stageB_mixed_1to8_plus9x2_randgap_basic_from_final_8000/checkpoints/best_agent.pt" \
    -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-)"
fi

BASE_CKPT="${BASE_CKPT:-$BASE_CKPT_DEFAULT}"
STAGEB_CKPT="${STAGEB_CKPT:-$STAGEB_CKPT_DEFAULT}"

TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0}"
MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_lstm_vel_token}"
SCENARIOS="${SCENARIOS:-1,2,3,4,5,6,7,8,9,10}"
SEED_BASE="${SEED_BASE:-42}"

case "$MODE" in
  smoke)
    NUM_ENVS="${NUM_ENVS:-16}"
    EVAL_STEPS="${EVAL_STEPS:-100}"
    ROUNDS="${ROUNDS:-1}"
    SCENARIOS="${SCENARIOS:-9}"
    ;;
  quick)
    NUM_ENVS="${NUM_ENVS:-256}"
    EVAL_STEPS="${EVAL_STEPS:-500}"
    ROUNDS="${ROUNDS:-1}"
    ;;
  full)
    NUM_ENVS="${NUM_ENVS:-512}"
    EVAL_STEPS="${EVAL_STEPS:-1000}"
    ROUNDS="${ROUNDS:-3}"
    ;;
  high)
    NUM_ENVS="${NUM_ENVS:-2048}"
    EVAL_STEPS="${EVAL_STEPS:-1000}"
    ROUNDS="${ROUNDS:-3}"
    ;;
  help|-h|--help)
    cat <<'USAGE'
Usage:
  bash compare_stageb_eval.sh [smoke|quick|full|high]

Defaults:
  smoke: NUM_ENVS=16,   EVAL_STEPS=100,  ROUNDS=1
  quick: NUM_ENVS=256,  EVAL_STEPS=500,  ROUNDS=1
  full:  NUM_ENVS=512,  EVAL_STEPS=1000, ROUNDS=3
  high:  NUM_ENVS=2048, EVAL_STEPS=1000, ROUNDS=3

Environment overrides:
  SCENARIOS=1,2,3,4,5,6,7,8,9,10
  NUM_ENVS=2048
  EVAL_STEPS=1000
  ROUNDS=5
  SEED_BASE=42
  BASE_CKPT=/path/to/final/best_agent.pt
  STAGEB_CKPT=/path/to/stageB/best_agent.pt
  TASK=Isaac-HiSAF-Go2-Avoidance-MultiDynamic-VelHist-Direct-v0

Examples:
  bash compare_stageb_eval.sh smoke
  bash compare_stageb_eval.sh full
  NUM_ENVS=2048 ROUNDS=5 bash compare_stageb_eval.sh high
  SCENARIOS=9,10 NUM_ENVS=2048 ROUNDS=5 bash compare_stageb_eval.sh high
USAGE
    exit 0
    ;;
  *)
    echo "[ERROR] Unknown mode: $MODE"
    echo "Use: smoke, quick, full, high, help"
    exit 1
    ;;
esac

if [ ! -f "$BASE_CKPT" ]; then
  echo "[ERROR] BASE_CKPT not found:"
  echo "  $BASE_CKPT"
  exit 1
fi

if [ ! -f "$STAGEB_CKPT" ]; then
  echo "[ERROR] STAGEB_CKPT not found:"
  echo "  $STAGEB_CKPT"
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="outputs/eval_compare/stageb_vs_final_${STAMP}"
LOG_DIR="$OUT_ROOT/logs"
RAW_CSV="$OUT_ROOT/raw_eval_results.csv"
SUMMARY_CSV="$OUT_ROOT/per_scenario_summary.csv"
AGG_CSV="$OUT_ROOT/aggregate_summary.csv"
REPORT="$OUT_ROOT/comparison_report.md"

mkdir -p "$OUT_ROOT" "$LOG_DIR"

cat > "$OUT_ROOT/run_config.txt" <<EOF
MODE=$MODE
TASK=$TASK
MODEL_TYPE=$MODEL_TYPE
SCENARIOS=$SCENARIOS
NUM_ENVS=$NUM_ENVS
EVAL_STEPS=$EVAL_STEPS
ROUNDS=$ROUNDS
SEED_BASE=$SEED_BASE
BASE_CKPT=$BASE_CKPT
STAGEB_CKPT=$STAGEB_CKPT
EOF

echo "============================================================"
echo "[HiSAF] Compare Stage B vs Final Eval"
echo "============================================================"
cat "$OUT_ROOT/run_config.txt"
echo "OUT_ROOT=$OUT_ROOT"
echo "============================================================"

run_one_eval() {
  local label="$1"
  local ckpt="$2"
  local round="$3"
  local seed="$4"

  local log="$LOG_DIR/${label}_round${round}_seed${seed}.log"

  echo
  echo "============================================================"
  echo "[HiSAF][EvalCompare] label=$label round=$round seed=$seed"
  echo "checkpoint=$ckpt"
  echo "============================================================"

  TASK="$TASK" \
  MODEL_TYPE="$MODEL_TYPE" \
  HISAF_MODEL_TYPE="$MODEL_TYPE" \
  CHECKPOINT="$ckpt" \
  NUM_ENVS="$NUM_ENVS" \
  EVAL_STEPS="$EVAL_STEPS" \
  SCENARIOS="$SCENARIOS" \
  SEED="$seed" \
  bash eval.sh 2>&1 | tee "$log"

  local csv_path
  csv_path="$(grep -E '^CSV=' "$log" | tail -n 1 | cut -d'=' -f2- || true)"

  if [ -z "$csv_path" ] || [ ! -f "$csv_path" ]; then
    echo "[ERROR] Could not locate eval summary CSV for $label round=$round"
    echo "Log: $log"
    exit 1
  fi

  echo "$label,$round,$seed,$ckpt,$csv_path,$log" >> "$OUT_ROOT/eval_runs_manifest.csv"
}

echo "label,round,seed,checkpoint,csv_path,log_path" > "$OUT_ROOT/eval_runs_manifest.csv"

for round in $(seq 1 "$ROUNDS"); do
  seed=$((SEED_BASE + round - 1))
  run_one_eval "final8000" "$BASE_CKPT" "$round" "$seed"
  run_one_eval "stageB8000" "$STAGEB_CKPT" "$round" "$seed"
done

"${HISAF_PY}" - <<'PY' "$OUT_ROOT" "$RAW_CSV" "$SUMMARY_CSV" "$AGG_CSV" "$REPORT"
from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

out_root = Path(sys.argv[1])
raw_csv = Path(sys.argv[2])
summary_csv = Path(sys.argv[3])
agg_csv = Path(sys.argv[4])
report = Path(sys.argv[5])

manifest = out_root / "eval_runs_manifest.csv"

records: list[dict[str, str]] = []

with manifest.open(newline="") as f:
    reader = csv.DictReader(f)
    for run in reader:
        csv_path = Path(run["csv_path"])
        with csv_path.open(newline="") as g:
            r = csv.DictReader(g)
            for row in r:
                rec = dict(row)
                rec["label"] = run["label"]
                rec["round"] = run["round"]
                rec["seed"] = run["seed"]
                rec["checkpoint"] = run["checkpoint"]
                rec["source_csv"] = run["csv_path"]
                rec["source_log"] = run["log_path"]
                records.append(rec)

if not records:
    raise SystemExit("No eval records found")

fieldnames = [
    "label",
    "round",
    "seed",
    "scenario",
    "reward_mean",
    "done",
    "done_count",
    "success_count",
    "success_rate",
    "success_rate_per_done",
    "collision_count",
    "collision_rate",
    "collision_rate_per_done",
    "out_of_road_count",
    "out_of_road_rate",
    "out_of_road_rate_per_done",
    "fall_count",
    "fall_rate",
    "fall_rate_per_done",
    "timeout_count",
    "timeout_rate",
    "timeout_rate_per_done",
    "checkpoint",
    "source_csv",
    "source_log",
]

with raw_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for rec in records:
        writer.writerow(rec)

def fnum(x: str, default: float = 0.0) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def metric(row: dict[str, str], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        value = row.get(key, "")
        if value not in ("", None):
            return fnum(value, default)
    return default

def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0

def stdev(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0

by_label_scenario: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
for rec in records:
    by_label_scenario[(rec["label"], str(rec["scenario"]))].append(rec)

summary_rows: list[dict[str, object]] = []

for (label, scenario), rows in sorted(
    by_label_scenario.items(),
    key=lambda kv: (int(float(kv[0][1])), kv[0][0]),
):
    success = [metric(r, "success_rate_per_done", "success_rate") for r in rows]
    reward = [metric(r, "reward_mean") for r in rows]
    collision = [metric(r, "collision_rate_per_done", "collision_rate", "collision_done_rate") for r in rows]
    outroad = [metric(r, "out_of_road_rate_per_done", "out_of_road_rate", "out_of_road_done_rate") for r in rows]
    fall = [metric(r, "fall_rate_per_done", "fall_rate", "fall_done_rate") for r in rows]
    timeout = [metric(r, "timeout_rate_per_done", "timeout_rate", "timeout_done_rate") for r in rows]
    done = [metric(r, "done_count", "done") for r in rows]

    summary_rows.append({
        "label": label,
        "scenario": scenario,
        "rounds": len(rows),
        "success_rate_mean": mean(success),
        "success_rate_std": stdev(success),
        "reward_mean": mean(reward),
        "reward_std": stdev(reward),
        "collision_rate_mean": mean(collision),
        "out_of_road_rate_mean": mean(outroad),
        "fall_rate_mean": mean(fall),
        "timeout_rate_mean": mean(timeout),
        "done_mean": mean(done),
    })

with summary_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)

by_label: dict[str, list[dict[str, object]]] = defaultdict(list)
for row in summary_rows:
    by_label[str(row["label"])].append(row)

agg_rows = []
for label, rows in sorted(by_label.items()):
    success_vals = [float(r["success_rate_mean"]) for r in rows]
    collision_vals = [float(r["collision_rate_mean"]) for r in rows]
    reward_vals = [float(r["reward_mean"]) for r in rows]
    agg_rows.append({
        "label": label,
        "num_scenarios": len(rows),
        "mean_success_across_scenarios": mean(success_vals),
        "mean_collision_across_scenarios": mean(collision_vals),
        "mean_reward_across_scenarios": mean(reward_vals),
    })

with agg_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
    writer.writeheader()
    writer.writerows(agg_rows)

summary_by_key = {(r["label"], str(r["scenario"])): r for r in summary_rows}
scenarios = sorted({str(r["scenario"]) for r in summary_rows}, key=lambda x: int(float(x)))
labels = sorted({str(r["label"]) for r in summary_rows})

final_label = "final8000"
stageb_label = "stageB8000"

def pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"

def num(x: float) -> str:
    return f"{x:.6f}"

agg_by_label = {r["label"]: r for r in agg_rows}

lines: list[str] = []
lines.append("# HiSAF Stage B vs Final Evaluation Report")
lines.append("")
lines.append("## Run configuration")
lines.append("")
for line in (out_root / "run_config.txt").read_text().splitlines():
    lines.append(f"- `{line}`")
lines.append("")
lines.append("## Aggregate comparison")
lines.append("")
lines.append("| checkpoint | scenarios | mean_success_across_scenarios | mean_collision_across_scenarios | mean_reward_across_scenarios |")
lines.append("|---|---:|---:|---:|---:|")
for label in labels:
    row = agg_by_label[label]
    lines.append(
        f"| {label} | {row['num_scenarios']} | "
        f"{pct(float(row['mean_success_across_scenarios']))} | "
        f"{pct(float(row['mean_collision_across_scenarios']))} | "
        f"{num(float(row['mean_reward_across_scenarios']))} |"
    )

if final_label in agg_by_label and stageb_label in agg_by_label:
    delta = float(agg_by_label[stageb_label]["mean_success_across_scenarios"]) - float(
        agg_by_label[final_label]["mean_success_across_scenarios"]
    )
    col_delta = float(agg_by_label[stageb_label]["mean_collision_across_scenarios"]) - float(
        agg_by_label[final_label]["mean_collision_across_scenarios"]
    )
    lines.append("")
    lines.append("## Overall delta")
    lines.append("")
    lines.append(f"- Success delta, StageB - Final: **{100.0 * delta:+.2f} pp**")
    lines.append(f"- Collision delta, StageB - Final: **{100.0 * col_delta:+.2f} pp**")

lines.append("")
lines.append("## Per-scenario success comparison")
lines.append("")
lines.append("| scenario | final_success_mean | final_success_std | stageB_success_mean | stageB_success_std | delta_pp | final_collision | stageB_collision |")
lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")

for sc in scenarios:
    frow = summary_by_key.get((final_label, sc))
    brow = summary_by_key.get((stageb_label, sc))

    fs = float(frow["success_rate_mean"]) if frow else math.nan
    fsd = float(frow["success_rate_std"]) if frow else math.nan
    fc = float(frow["collision_rate_mean"]) if frow else math.nan

    bs = float(brow["success_rate_mean"]) if brow else math.nan
    bsd = float(brow["success_rate_std"]) if brow else math.nan
    bc = float(brow["collision_rate_mean"]) if brow else math.nan

    delta = bs - fs if not (math.isnan(bs) or math.isnan(fs)) else math.nan

    def pp_or_na(x: float) -> str:
        if math.isnan(x):
            return "NA"
        return f"{100.0 * x:.2f}%"

    def delta_or_na(x: float) -> str:
        if math.isnan(x):
            return "NA"
        return f"{100.0 * x:+.2f}"

    lines.append(
        f"| {sc} | {pp_or_na(fs)} | {pp_or_na(fsd)} | "
        f"{pp_or_na(bs)} | {pp_or_na(bsd)} | {delta_or_na(delta)} | "
        f"{pp_or_na(fc)} | {pp_or_na(bc)} |"
    )

lines.append("")
lines.append("## Data files")
lines.append("")
lines.append(f"- Raw per-run results: `{raw_csv}`")
lines.append(f"- Per-scenario summary: `{summary_csv}`")
lines.append(f"- Aggregate summary: `{agg_csv}`")
lines.append(f"- Eval run manifest: `{manifest}`")

report.write_text("\n".join(lines) + "\n")

print("============================================================")
print("[HiSAF][EvalCompare] Report written")
print(f"RAW_CSV={raw_csv}")
print(f"SUMMARY_CSV={summary_csv}")
print(f"AGG_CSV={agg_csv}")
print(f"REPORT={report}")
print("============================================================")
PY

echo
echo "============================================================"
echo "[HiSAF] Comparison finished"
echo "OUT_ROOT=$OUT_ROOT"
echo "RAW_CSV=$RAW_CSV"
echo "SUMMARY_CSV=$SUMMARY_CSV"
echo "AGG_CSV=$AGG_CSV"
echo "REPORT=$REPORT"
echo "============================================================"
cat "$REPORT"
