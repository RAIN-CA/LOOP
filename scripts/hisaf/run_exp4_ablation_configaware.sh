#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

MODE="${EXP4_MODE:-full}"
GROUP_LIST="${EXP4_GROUPS:-original,dynamic_transfer}"
REGISTRY="${EXP4_REGISTRY:-configs/eval/exp4_model_registry.csv}"
LABELS_FILE="${EXP4_LABELS_FILE:-configs/eval/exp4_model_labels.txt}"
LABELS="${EXP4_LABELS:-$(cat "${LABELS_FILE}")}"
FORCE_EVAL="${FORCE_EVAL:-1}"

LOG_ROOT="${EXP4_LOG_ROOT:-outputs/exp4_ablation/logs}"
mkdir -p "${LOG_ROOT}"

STAMP="${EXP4_STAMP:-$(date +%Y%m%d_%H%M%S)}"

echo "============================================================"
echo "[HiSAF] Exp4 config-aware ablation eval"
echo "MODE=${MODE}"
echo "GROUP_LIST=${GROUP_LIST}"
echo "REGISTRY=${REGISTRY}"
echo "LABELS=${LABELS}"
echo "FORCE_EVAL=${FORCE_EVAL}"
echo "STAMP=${STAMP}"
echo "============================================================"

"${HISAF_PY}" scripts/hisaf/prepare_exp4_ablation_registry.py

if [ -s configs/eval/exp4_missing_models.txt ]; then
  echo "[ERROR] Missing Exp4 models:"
  cat configs/eval/exp4_missing_models.txt
  exit 1
fi

get_registry_row() {
  local label="$1"
  "${HISAF_PY}" - "$REGISTRY" "$label" <<'PY'
import csv
import sys

registry, label = sys.argv[1], sys.argv[2]
with open(registry, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get("label") == label:
            print("\t".join([
                row.get("label", ""),
                row.get("checkpoint", ""),
                row.get("train_config", ""),
                row.get("model_type", ""),
            ]))
            raise SystemExit(0)
raise SystemExit(f"[ERROR] label not found in registry: {label}")
PY
}

run_one() {
  local group="$1"
  local label="$2"

  local row
  row="$(get_registry_row "${label}")"

  local row_label checkpoint train_config model_type
  IFS=$'\t' read -r row_label checkpoint train_config model_type <<< "${row}"

  if [ ! -f "${checkpoint}" ]; then
    echo "[ERROR] checkpoint missing for ${label}: ${checkpoint}" >&2
    return 1
  fi

  if [ ! -f "${train_config}" ]; then
    echo "[ERROR] train_config missing for ${label}: ${train_config}" >&2
    return 1
  fi

  local task scenarios suite_root
  case "${group}" in
    original)
      task="Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0"
      scenarios="1,2,3,4,5,6,7,8"
      suite_root="outputs/eval_suites/suite_${STAMP}_exp4_ablation_original_${label}"
      ;;
    dynamic_transfer)
      task="Isaac-HiSAF-Go2-Avoidance-DynamicTransfer-VelHist-Direct-v0"
      scenarios="11,12,13,14"
      suite_root="outputs/eval_suites/suite_${STAMP}_exp4_ablation_dynamic_transfer_${label}"
      ;;
    *)
      echo "[ERROR] unknown EXP4 group: ${group}" >&2
      return 1
      ;;
  esac

  local log_file="${LOG_ROOT}/exp4_${MODE}_${group}_${label}_${STAMP}.log"

  echo "------------------------------------------------------------"
  echo "[RUN] group=${group} label=${label}"
  echo "checkpoint=${checkpoint}"
  echo "train_config=${train_config}"
  echo "model_type=${model_type}"
  echo "task=${task}"
  echo "scenarios=${scenarios}"
  echo "suite_root=${suite_root}"
  echo "log_file=${log_file}"
  echo "------------------------------------------------------------"

  (
    set -euo pipefail

    unset HISAF_EXPERIMENT_CONFIG
    unset HISAF_MODEL_TYPE
    unset HISAF_MODEL_HISTORY_LEN
    unset HISAF_MODEL_FUTURE_STEPS
    unset HISAF_MODEL_D_MODEL
    unset HISAF_MODEL_NHEAD
    unset HISAF_MODEL_GOAL_EMBED_DIM
    unset HISAF_MODEL_HEAD_HIDDEN_DIM
    unset HISAF_MODEL_VELOCITY_DIM
    unset HISAF_MODEL_VELOCITY_FUSION
    unset HISAF_MODEL_USE_VELOCITY_TOKEN
    unset HISAF_MODEL_USE_TIME_EMBEDDING
    unset HISAF_MODEL_USE_FUTURE_ROLLOUT
    unset HISAF_MODEL_USE_TRANSFORMER_DECODER
    unset HISAF_MODEL_USE_GOAL_CROSS_ATTN_DECODER
    unset CHECKPOINT
    unset HISAF_CHECKPOINT

    EXPERIMENT_CONFIG="${train_config}" \
    MODEL_REGISTRY="${REGISTRY}" \
    MODEL_LABELS="${label}" \
    BASELINE_LABEL="${label}" \
    TASK="${task}" \
    SCENARIOS="${scenarios}" \
    MODEL_TYPE="${model_type}" \
    NUM_ENVS="${NUM_ENVS:-}" \
    EVAL_STEPS="${EVAL_STEPS:-}" \
    ROUNDS="${ROUNDS:-}" \
    SEED_BASE="${SEED_BASE:-42}" \
    FORCE_EVAL="${FORCE_EVAL}" \
    SUITE_ROOT="${suite_root}" \
    ACTION_HOLD="${ACTION_HOLD:-1}" \
    bash eval_checkpoint_suite.sh "${MODE}"

    # Add Exp4 metadata for clean downstream summarization.
    {
      echo "exp4_group=${group}"
      echo "exp4_label=${label}"
      echo "exp4_baseline_label=final8000"
    } >> "${suite_root}/run_config.txt"
  ) 2>&1 | tee "${log_file}"
}

IFS=',' read -ra GROUP_ARRAY <<< "${GROUP_LIST}"
IFS=',' read -ra LABEL_ARRAY <<< "${LABELS}"

for group in "${GROUP_ARRAY[@]}"; do
  group="$(echo "${group}" | xargs)"
  [ -n "${group}" ] || continue

  for label in "${LABEL_ARRAY[@]}"; do
    label="$(echo "${label}" | xargs)"
    [ -n "${label}" ] || continue

    run_one "${group}" "${label}"
  done
done

echo "============================================================"
echo "[HiSAF] Summarize Exp4"
echo "============================================================"

"${HISAF_PY}" scripts/hisaf/summarize_exp4_ablation.py \
  --pattern "suite_${STAMP}_exp4_ablation_*" \
  --baseline-label final8000 || true

echo "============================================================"
echo "[OK] Exp4 config-aware eval completed"
echo "Summary:"
echo "  outputs/exp4_ablation/exp4_ablation_summary_latest.md"
echo "  outputs/exp4_ablation/exp4_ablation_summary_latest.csv"
echo "============================================================"

cat outputs/exp4_ablation/exp4_ablation_summary_latest.md 2>/dev/null || true
