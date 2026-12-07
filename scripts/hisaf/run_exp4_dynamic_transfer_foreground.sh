#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

STAMP=""
NUM_ENVS="2048"
EVAL_STEPS="1000"
ROUNDS="3"
FORCE_EVAL="1"
REGISTRY="configs/eval/exp4_model_registry.csv"
LABELS_FILE="configs/eval/exp4_model_labels.txt"
LABELS=""

usage() {
  cat <<'EOF'
Usage:
  bash scripts/hisaf/run_exp4_dynamic_transfer_foreground.sh \
    --stamp STAMP \
    --num-envs 2048 \
    --steps 1000 \
    --rounds 3 \
    --force 1

Options:
  --stamp       Exp4 stamp used in suite/log names.
  --num-envs    Number of parallel envs. Default: 2048.
  --steps       Eval steps. Default: 1000.
  --rounds      Eval rounds. Default: 3.
  --force       Force re-eval. Default: 1.
  --registry    Registry CSV. Default: configs/eval/exp4_model_registry.csv
  --labels      Comma-separated model labels. Default: configs/eval/exp4_model_labels.txt
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --stamp)
      STAMP="$2"
      shift 2
      ;;
    --num-envs)
      NUM_ENVS="$2"
      shift 2
      ;;
    --steps)
      EVAL_STEPS="$2"
      shift 2
      ;;
    --rounds)
      ROUNDS="$2"
      shift 2
      ;;
    --force)
      FORCE_EVAL="$2"
      shift 2
      ;;
    --registry)
      REGISTRY="$2"
      shift 2
      ;;
    --labels)
      LABELS="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [ -z "${STAMP}" ]; then
  STAMP="$(date +%Y%m%d_%H%M%S)_exp4_dynamic_transfer"
fi

if [ -z "${LABELS}" ]; then
  LABELS="$(cat "${LABELS_FILE}")"
fi

mkdir -p outputs/exp4_ablation/logs

LOG_FILE="outputs/exp4_ablation/logs/${STAMP}.foreground.log"

echo "============================================================"
echo "[HiSAF] Exp4 dynamic transfer foreground run"
echo "============================================================"
echo "STAMP=${STAMP}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "EVAL_STEPS=${EVAL_STEPS}"
echo "ROUNDS=${ROUNDS}"
echo "FORCE_EVAL=${FORCE_EVAL}"
echo "REGISTRY=${REGISTRY}"
echo "LABELS=${LABELS}"
echo "LOG_FILE=${LOG_FILE}"
echo "============================================================"

EXP4_MODE=full \
EXP4_GROUPS=dynamic_transfer \
EXP4_LABELS="${LABELS}" \
EXP4_REGISTRY="${REGISTRY}" \
NUM_ENVS="${NUM_ENVS}" \
EVAL_STEPS="${EVAL_STEPS}" \
ROUNDS="${ROUNDS}" \
FORCE_EVAL="${FORCE_EVAL}" \
EXP4_STAMP="${STAMP}" \
bash scripts/hisaf/run_exp4_ablation_configaware.sh \
  2>&1 | tee "${LOG_FILE}"

RUN_STATUS="${PIPESTATUS[0]}"

echo "============================================================"
echo "[HiSAF] foreground run finished with status=${RUN_STATUS}"
echo "LOG_FILE=${LOG_FILE}"
echo "============================================================"

if [ "${RUN_STATUS}" -ne 0 ]; then
  exit "${RUN_STATUS}"
fi

echo
echo "============================================================"
echo "[HiSAF] Generate clean dynamic_transfer summary"
echo "============================================================"

"${HISAF_PY}" scripts/hisaf/summarize_exp4_ablation.py \
  --pattern "suite_${STAMP}_exp4_ablation_dynamic_transfer_*" \
  --baseline-label final8000

cp outputs/exp4_ablation/exp4_ablation_summary_latest.md \
   "outputs/exp4_ablation/exp4_ablation_summary_${STAMP}_dynamic_transfer_clean.md"

cp outputs/exp4_ablation/exp4_ablation_summary_latest.csv \
   "outputs/exp4_ablation/exp4_ablation_summary_${STAMP}_dynamic_transfer_clean.csv"

echo
echo "============================================================"
echo "[HiSAF] Clean dynamic_transfer summary"
echo "============================================================"
cat "outputs/exp4_ablation/exp4_ablation_summary_${STAMP}_dynamic_transfer_clean.md"

echo
echo "============================================================"
echo "[OK] done"
echo "Summary:"
echo "  outputs/exp4_ablation/exp4_ablation_summary_${STAMP}_dynamic_transfer_clean.md"
echo "  outputs/exp4_ablation/exp4_ablation_summary_${STAMP}_dynamic_transfer_clean.csv"
echo "Log:"
echo "  ${LOG_FILE}"
echo "============================================================"
