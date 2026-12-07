#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/scripts/hisaf/_hisaf_bootstrap.sh

if [ -n "${EXPERIMENT_CONFIG:-}" ]; then
  eval "$("${HISAF_PY}" scripts/hisaf/export_experiment_config.py "$EXPERIMENT_CONFIG" eval)"
  export HISAF_EXPERIMENT_CONFIG_LOADED_EVAL=1
fi


TASK="${TASK:-Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0}"
MODEL_TYPE="${MODEL_TYPE:-temporal_predictive_lstm_vel_token}"
NUM_ENVS="${NUM_ENVS:-512}"
EVAL_STEPS="${EVAL_STEPS:-100}"
ACTION_HOLD="${ACTION_HOLD:-1}"
SCENARIOS="${SCENARIOS:-1,2,3,4,5,6,7,8}"
SEED="${SEED:-42}"
SUCCESS_ROAD_TOLERANCE_M="${SUCCESS_ROAD_TOLERANCE_M:-0.0}"
SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M="${SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M:-0.0}"
SUCCESS_IGNORE_OUT_OF_ROAD="${SUCCESS_IGNORE_OUT_OF_ROAD:-0}"
HARD_ROAD_TOLERANCE_M="${HARD_ROAD_TOLERANCE_M:-0.0}"
MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M="${MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M:-0.0}"
HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION="${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION:-0}"
HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD="${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD:-0}"

SUCCESS_IGNORE_OUT_OF_ROAD_HYDRA="false"
case "${SUCCESS_IGNORE_OUT_OF_ROAD,,}" in
  1|true|yes|on)
    SUCCESS_IGNORE_OUT_OF_ROAD_HYDRA="true"
    ;;
esac

MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION_HYDRA="false"
case "${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION,,}" in
  1|true|yes|on)
    MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION_HYDRA="true"
    ;;
esac

MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD_HYDRA="false"
case "${HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD,,}" in
  1|true|yes|on)
    MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD_HYDRA="true"
    ;;
esac

export HISAF_USE_TRANSFORMER_MODEL=1
export HISAF_MODEL_TYPE="${MODEL_TYPE}"
export MODEL_TYPE="${MODEL_TYPE}"
export HISAF_YAW_CONTROL_MODE="${HISAF_YAW_CONTROL_MODE:-goal_heading}"

# Keep eval clean and deterministic-ish.
export HISAF_METRICS_ENABLE="${HISAF_METRICS_ENABLE:-1}"
export HISAF_METRICS_CSV="${HISAF_METRICS_CSV:-0}"
export HISAF_REWARD_ENV_CSV="${HISAF_REWARD_ENV_CSV:-0}"
export HISAF_STRICT_LOCO_LOAD="${HISAF_STRICT_LOCO_LOAD:-1}"
export HISAF_DIRECT_LOCO_CLAMP_ACTION="${HISAF_DIRECT_LOCO_CLAMP_ACTION:-0}"

# Resolve checkpoint.
CHECKPOINT="${CHECKPOINT:-${HISAF_CHECKPOINT:-}}"

if [ -z "${CHECKPOINT}" ]; then
  # Prefer latest run matching the current velocity-token experiment; fallback to latest best_agent.
  CHECKPOINT="$(find logs/skrl/hisaf_go2_avoidance_direct -path "*/checkpoints/best_agent.pt" -printf "%T@ %p\n" 2>/dev/null \
    | grep -E "vel_token|VelHist|predictive_lstm" \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2- || true)"
fi

if [ -z "${CHECKPOINT}" ] || [ ! -f "${CHECKPOINT}" ]; then
  echo "[HiSAF][Eval][ERROR] checkpoint not found."
  echo "Set CHECKPOINT=/path/to/best_agent.pt bash eval.sh"
  echo
  echo "Recent checkpoints:"
  find logs/skrl/hisaf_go2_avoidance_direct -path "*/checkpoints/*.pt" -printf "%T@ %p\n" 2>/dev/null \
    | sort -nr \
    | head -n 30 \
    | cut -d' ' -f2-
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${OUT_ROOT:-outputs/eval/eval_${STAMP}_${NUM_ENVS}env_${EVAL_STEPS}steps}"
mkdir -p "${OUT_ROOT}"/{json,logs}

echo "============================================================"
echo "[HiSAF] eval.sh"
echo "============================================================"
echo "TIME=$(date --iso-8601=seconds)"
echo "TASK=${TASK}"
echo "MODEL_TYPE=${MODEL_TYPE}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "EVAL_STEPS=${EVAL_STEPS}"
echo "ACTION_HOLD=${ACTION_HOLD}"
echo "SCENARIOS=${SCENARIOS}"
echo "SEED=${SEED}"
echo "SUCCESS_ROAD_TOLERANCE_M=${SUCCESS_ROAD_TOLERANCE_M}"
echo "SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M=${SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M}"
echo "SUCCESS_IGNORE_OUT_OF_ROAD=${SUCCESS_IGNORE_OUT_OF_ROAD_HYDRA}"
echo "HARD_ROAD_TOLERANCE_M=${HARD_ROAD_TOLERANCE_M}"
echo "MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M=${MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M}"
echo "HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION=${MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION_HYDRA}"
echo "HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD=${MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD_HYDRA}"
echo "CHECKPOINT=${CHECKPOINT}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "============================================================"

IFS=',' read -ra SCENARIO_ARRAY <<< "${SCENARIOS}"

for SCENARIO in "${SCENARIO_ARRAY[@]}"; do
  SCENARIO="$(echo "${SCENARIO}" | xargs)"
  [ -z "${SCENARIO}" ] && continue

  JSON_OUT="${OUT_ROOT}/json/scenario_${SCENARIO}.json"
  LOG_OUT="${OUT_ROOT}/logs/scenario_${SCENARIO}.log"

  echo
  echo "============================================================"
  echo "[HiSAF][Eval] Scenario ${SCENARIO}"
  echo "JSON_OUT=${JSON_OUT}"
  echo "LOG_OUT=${LOG_OUT}"
  echo "============================================================"

  HISAF_EVAL_SCENARIO="${SCENARIO}" \
  "${HISAF_PY}" scripts/skrl/eval.py \
    --task "${TASK}" \
    --num_envs "${NUM_ENVS}" \
    --checkpoint "${CHECKPOINT}" \
    --steps "${EVAL_STEPS}" \
    --action_hold "${ACTION_HOLD}" \
    --seed "${SEED}" \
    --output_json "${JSON_OUT}" \
    env.force_scenario="${SCENARIO}" \
    env.success_road_tolerance_m="${SUCCESS_ROAD_TOLERANCE_M}" \
    env.success_multi_dynamic_road_tolerance_m="${SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M}" \
    env.success_ignore_out_of_road="${SUCCESS_IGNORE_OUT_OF_ROAD_HYDRA}" \
    env.hard_road_tolerance_m="${HARD_ROAD_TOLERANCE_M}" \
    env.multi_dynamic_hard_road_tolerance_m="${MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M}" \
    env.multi_dynamic_ignore_out_of_road_termination="${MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION_HYDRA}" \
    env.multi_dynamic_ignore_out_of_road_reward="${MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD_HYDRA}" \
    2>&1 | tee "${LOG_OUT}"
done

HISAF_EVAL_OUT_ROOT="${OUT_ROOT}" "${HISAF_PY}" - <<'PY'
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

out_root = Path(os.environ["HISAF_EVAL_OUT_ROOT"])
json_dir = out_root / "json"
rows = []

def _scenario_sort_key(path: Path):
    stem = path.stem.replace("scenario_", "")
    try:
        return int(stem)
    except Exception:
        return stem

for p in sorted(json_dir.glob("scenario_*.json"), key=_scenario_sort_key):
    with p.open() as f:
        rows.append(json.load(f))

if not rows:
    raise SystemExit("[ERROR] No eval JSON files found")

preferred_cols = [
    "scenario",
    "task",
    "model_type",
    "num_envs",
    "steps",
    "action_hold",
    "policy_query_count",
    "reward_mean",
    "done_count",
    "success_count",
    "success_rate_per_done",
    "goal_reach_success_count",
    "goal_reach_success_rate_per_done",
    "road_offset_ratio_done_mean",
    "road_offset_gt_5pct_count",
    "road_offset_gt_5pct_rate_per_done",
    "road_offset_gt_10pct_count",
    "road_offset_gt_10pct_rate_per_done",
    "road_offset_gt_15pct_count",
    "road_offset_gt_15pct_rate_per_done",
    "collision_count",
    "collision_rate_per_done",
    "out_of_road_count",
    "out_of_road_rate_per_done",
    "termination_out_of_road_count",
    "termination_out_of_road_rate_per_done",
    "success_out_of_road_count",
    "success_out_of_road_rate_per_done",
    "success_road_tolerance_m",
    "success_multi_dynamic_road_tolerance_m",
    "success_ignore_out_of_road",
    "hard_road_tolerance_m",
    "multi_dynamic_hard_road_tolerance_m",
    "multi_dynamic_ignore_out_of_road_termination",
    "multi_dynamic_ignore_out_of_road_reward",
    "fall_count",
    "fall_rate_per_done",
    "timeout_count",
    "timeout_rate_per_done",
    "terminated_count",
    "truncated_count",
    "elapsed_s",
    "checkpoint",
]

all_cols = []
for c in preferred_cols:
    if any(c in r for r in rows):
        all_cols.append(c)
for r in rows:
    for c in r.keys():
        if c not in all_cols:
            all_cols.append(c)

csv_path = out_root / "eval_summary.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=all_cols)
    writer.writeheader()
    for r in rows:
        writer.writerow(r)

def mean(key):
    vals = [float(r.get(key, 0.0)) for r in rows]
    return sum(vals) / max(len(vals), 1)

total_done = sum(float(r.get("done_count", 0.0)) for r in rows)
total_success = sum(float(r.get("success_count", 0.0)) for r in rows)
total_collision = sum(float(r.get("collision_count", 0.0)) for r in rows)
total_out_of_road = sum(float(r.get("out_of_road_count", 0.0)) for r in rows)
total_fall = sum(float(r.get("fall_count", 0.0)) for r in rows)
total_timeout = sum(float(r.get("timeout_count", 0.0)) for r in rows)
denom = max(total_done, 1.0)

md_path = out_root / "eval_report.md"
with md_path.open("w") as f:
    f.write("# HiSAF Evaluation Report\n\n")
    f.write(f"- Task: `{rows[0].get('task', '')}`\n")
    f.write(f"- Model type: `{rows[0].get('model_type', '')}`\n")
    f.write(f"- Checkpoint: `{rows[0].get('checkpoint', '')}`\n")
    f.write(f"- Num envs: `{rows[0].get('num_envs', '')}`\n")
    f.write(f"- Steps per scenario: `{rows[0].get('steps', '')}`\n")
    f.write(f"- Action hold: `{rows[0].get('action_hold', '1')}`\n")
    f.write(f"- Scenarios: `{', '.join(str(r.get('scenario')) for r in rows)}`\n\n")

    f.write("## Aggregate\n\n")
    f.write(f"- Mean reward across scenario means: `{mean('reward_mean'):.6f}`\n")
    f.write(f"- Total done count: `{total_done:.0f}`\n")
    f.write(f"- Success rate per done: `{total_success / denom:.6f}`\n")
    f.write(f"- Collision rate per done: `{total_collision / denom:.6f}`\n")
    f.write(f"- Out-of-road rate per done: `{total_out_of_road / denom:.6f}`\n")
    f.write(f"- Fall rate per done: `{total_fall / denom:.6f}`\n")
    f.write(f"- Timeout rate per done: `{total_timeout / denom:.6f}`\n\n")

    f.write("## Per-scenario summary\n\n")
    f.write("| scenario | reward_mean | done | success_rate | collision_rate | out_of_road_rate | fall_rate | timeout_rate |\n")
    f.write("|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in rows:
        f.write(
            f"| {r.get('scenario')} "
            f"| {float(r.get('reward_mean', 0.0)):.6f} "
            f"| {float(r.get('done_count', 0.0)):.0f} "
            f"| {float(r.get('success_rate_per_done', 0.0)):.6f} "
            f"| {float(r.get('collision_rate_per_done', 0.0)):.6f} "
            f"| {float(r.get('out_of_road_rate_per_done', 0.0)):.6f} "
            f"| {float(r.get('fall_rate_per_done', 0.0)):.6f} "
            f"| {float(r.get('timeout_rate_per_done', 0.0)):.6f} |\n"
        )

print("============================================================")
print("[HiSAF][Eval] Aggregated report written")
print(f"CSV={csv_path}")
print(f"REPORT={md_path}")
print("============================================================")
print(md_path.read_text())
PY

echo
echo "============================================================"
echo "[HiSAF] eval finished"
echo "OUT_ROOT=${OUT_ROOT}"
echo "REPORT=${OUT_ROOT}/eval_report.md"
echo "CSV=${OUT_ROOT}/eval_summary.csv"
echo "============================================================"
