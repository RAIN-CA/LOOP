#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

EXP3_MODE="${EXP3_MODE:-high}"
ACTION_HOLDS="${ACTION_HOLDS:-1,2,4,8}"
EXP3_GROUPS="${EXP3_GROUPS:-dynamic_transfer}"
MODEL_LABELS="${MODEL_LABELS:-final8000}"
BASELINE_LABEL="${BASELINE_LABEL:-final8000}"
FORCE_EVAL="${FORCE_EVAL:-1}"
STAMP="$(date +%Y%m%d_%H%M%S)"

echo "============================================================"
echo "[Exp3A] launcher started"
echo "EXP3_MODE=$EXP3_MODE"
echo "EXP3_GROUPS=$EXP3_GROUPS"
echo "ACTION_HOLDS=$ACTION_HOLDS"
echo "MODEL_LABELS=$MODEL_LABELS"
echo "BASELINE_LABEL=$BASELINE_LABEL"
echo "FORCE_EVAL=$FORCE_EVAL"
echo "STAMP=$STAMP"
echo "============================================================"

run_group() {
  local group="$1"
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
      echo "[ERROR] unknown EXP3 group: $group"
      echo "Use original,dynamic_transfer,hard_transfer"
      exit 1
      ;;
  esac

  IFS=',' read -ra HOLDS <<< "$ACTION_HOLDS"
  for hold in "${HOLDS[@]}"; do
    hold="$(echo "$hold" | xargs)"
    [ -z "$hold" ] && continue

    echo "============================================================"
    echo "[Exp3A] group=$group action_hold=$hold"
    echo "task=$task"
    echo "scenarios=$scenarios"
    echo "mode=$EXP3_MODE"
    echo "============================================================"

    TASK="$task" \
    SCENARIOS="$scenarios" \
    ACTION_HOLD="$hold" \
    MODEL_LABELS="$MODEL_LABELS" \
    BASELINE_LABEL="$BASELINE_LABEL" \
    FORCE_EVAL="$FORCE_EVAL" \
    SUITE_ROOT="outputs/eval_suites/suite_${STAMP}_exp3_action_hold_${group}_h${hold}" \
    bash eval_checkpoint_suite.sh "$EXP3_MODE"

    {
      echo "exp3_group=$group"
      echo "action_hold=$hold"
    } >> "outputs/eval_suites/suite_${STAMP}_exp3_action_hold_${group}_h${hold}/run_config.txt"
  done
}

IFS=',' read -ra EXP3_GROUP_ARRAY <<< "$EXP3_GROUPS"
for group in "${EXP3_GROUP_ARRAY[@]}"; do
  group="$(echo "$group" | xargs)"
  [ -z "$group" ] && continue
  run_group "$group"
done

"${HISAF_PY}" scripts/hisaf/summarize_exp3_action_hold.py \
  --pattern "suite_${STAMP}_exp3_action_hold_*"

echo "============================================================"
echo "[OK] Exp.3A action-hold finished"
echo "Summary:"
echo "  outputs/exp3_action_hold/exp3_action_hold_summary_latest.md"
echo "  outputs/exp3_action_hold/exp3_action_hold_summary_latest.csv"
echo "============================================================"
