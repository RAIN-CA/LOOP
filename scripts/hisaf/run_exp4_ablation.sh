#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

EXP4_MODE="${EXP4_MODE:-high}"
EXP4_GROUPS="${EXP4_GROUPS:-dynamic_transfer}"
EXP4_STAMP="$(date +%Y%m%d_%H%M%S)"
FORCE_EVAL="${FORCE_EVAL:-1}"
BASELINE_LABEL="${BASELINE_LABEL:-final8000}"

REGISTRY_TYPED="configs/eval/exp4_model_registry.csv"
REGISTRY_COMPAT="configs/eval/exp4_model_registry_compat.csv"
LABELS_FILE="configs/eval/exp4_model_labels.txt"

"${HISAF_PY}" scripts/hisaf/prepare_exp4_ablation_registry.py

if [ -n "${MODEL_LABELS:-}" ]; then
  LABELS="$MODEL_LABELS"
else
  LABELS="$(cat "$LABELS_FILE")"
fi

model_type_for_label() {
  local label="$1"
  "${HISAF_PY}" - "$REGISTRY_TYPED" "$label" <<'PY2'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
label = sys.argv[2]

with path.open(newline="") as f:
    for row in csv.DictReader(f):
        if row["label"] == label:
            print(row.get("model_type") or "temporal_predictive_lstm_vel_token")
            raise SystemExit(0)

raise SystemExit(f"[ERROR] label not found in {path}: {label}")
PY2
}

run_one() {
  local group="$1"
  local label="$2"
  local task=""
  local scenarios=""

  case "$group" in
    original)
      task="Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0"
      scenarios="1,2,3,4,5,6,7,8"
      ;;
    dynamic_transfer)
      task="Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0"
      scenarios="11,12,13,14"
      ;;
    hard_transfer)
      task="Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0"
      scenarios="11,13,14"
      ;;
    *)
      echo "[ERROR] unknown EXP4_GROUP: $group"
      echo "Use original,dynamic_transfer,hard_transfer"
      exit 1
      ;;
  esac

  local model_type
  model_type="$(model_type_for_label "$label")"

  local suite_root="outputs/eval_suites/suite_${EXP4_STAMP}_exp4_ablation_${group}_${label}"

  echo "============================================================"
  echo "[Exp4] group=$group label=$label"
  echo "task=$task"
  echo "scenarios=$scenarios"
  echo "model_type=$model_type"
  echo "mode=$EXP4_MODE"
  echo "suite_root=$suite_root"
  echo "============================================================"

  TASK="$task" \
  SCENARIOS="$scenarios" \
  MODEL_TYPE="$model_type" \
  MODEL_LABELS="$label" \
  BASELINE_LABEL="$label" \
  MODEL_REGISTRY="$REGISTRY_COMPAT" \
  FORCE_EVAL="$FORCE_EVAL" \
  SUITE_ROOT="$suite_root" \
  ACTION_HOLD=1 \
  bash eval_checkpoint_suite.sh "$EXP4_MODE"

  {
    echo "exp4_group=$group"
    echo "exp4_label=$label"
    echo "exp4_baseline_label=$BASELINE_LABEL"
  } >> "$suite_root/run_config.txt"
}

echo "============================================================"
echo "[Exp4] Ablation launcher"
echo "EXP4_MODE=$EXP4_MODE"
echo "EXP4_GROUPS=$EXP4_GROUPS"
echo "LABELS=$LABELS"
echo "FORCE_EVAL=$FORCE_EVAL"
echo "EXP4_STAMP=$EXP4_STAMP"
echo "============================================================"

IFS=',' read -ra GROUP_ARRAY <<< "$EXP4_GROUPS"
IFS=',' read -ra LABEL_ARRAY <<< "$LABELS"

for group in "${GROUP_ARRAY[@]}"; do
  group="$(echo "$group" | xargs)"
  [ -z "$group" ] && continue

  for label in "${LABEL_ARRAY[@]}"; do
    label="$(echo "$label" | xargs)"
    [ -z "$label" ] && continue
    run_one "$group" "$label"
  done
done

"${HISAF_PY}" scripts/hisaf/summarize_exp4_ablation.py \
  --pattern "suite_${EXP4_STAMP}_exp4_ablation_*" \
  --baseline-label "$BASELINE_LABEL"

echo "============================================================"
echo "[OK] Exp.4 ablation finished"
echo "Summary:"
echo "  outputs/exp4_ablation/exp4_ablation_summary_latest.md"
echo "  outputs/exp4_ablation/exp4_ablation_summary_latest.csv"
echo "Registry:"
echo "  configs/eval/exp4_model_registry.csv"
echo "  configs/eval/exp4_model_labels.txt"
echo "============================================================"
