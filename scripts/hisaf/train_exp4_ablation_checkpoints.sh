#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"/../../scripts/hisaf/_hisaf_bootstrap.sh

# Default:
#   refresh registry -> read configs/eval/exp4_missing_models.txt -> train missing configs only
#
# Override:
#   ABLATION_CONFIGS=config1.yaml,config2.yaml bash scripts/hisaf/train_exp4_ablation_checkpoints.sh
#
# Flags:
#   SKIP_EXISTING=1  skip already-registered checkpoints
#   DRY_RUN=1        print training commands without running them

SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"

refresh_registry() {
  "${HISAF_PY}" scripts/hisaf/prepare_exp4_ablation_registry.py
}

configs_from_missing() {
  if [ ! -f configs/eval/exp4_missing_models.txt ]; then
    return 0
  fi
  awk -F',' 'NF >= 3 {print $3}' configs/eval/exp4_missing_models.txt
}

label_from_config() {
  local cfg="$1"
  case "$cfg" in
    *ablation_configurable_full.yaml) echo "ablation_configurable_full" ;;
    *ablation_no_velocity_token.yaml) echo "ablation_no_velocity_token" ;;
    *ablation_no_future_rollout.yaml) echo "ablation_no_future_rollout" ;;
    *ablation_no_goal_cross_attn_decoder.yaml) echo "ablation_no_goal_cross_attn_decoder" ;;
    *ablation_no_velocity_token_no_future_rollout.yaml) echo "ablation_no_velocity_token_no_future_rollout" ;;
    *) basename "$cfg" .yaml ;;
  esac
}

checkpoint_exists_for_label() {
  local label="$1"

  if [ ! -f configs/eval/exp4_model_registry.csv ]; then
    return 1
  fi

  "${HISAF_PY}" - "$label" <<'PY_CHECK'
import csv
import sys
from pathlib import Path

label = sys.argv[1]
path = Path("configs/eval/exp4_model_registry.csv")

if not path.exists():
    raise SystemExit(1)

with path.open(newline="") as f:
    for row in csv.DictReader(f):
        ckpt = Path(row.get("checkpoint", ""))
        if row.get("label") == label and ckpt.exists():
            raise SystemExit(0)

raise SystemExit(1)
PY_CHECK
}

refresh_registry

if [ -n "${ABLATION_CONFIGS:-}" ]; then
  IFS=',' read -ra CFG_ARRAY <<< "$ABLATION_CONFIGS"
else
  mapfile -t CFG_ARRAY < <(configs_from_missing)
fi

if [ "${#CFG_ARRAY[@]}" -eq 0 ]; then
  echo "============================================================"
  echo "[OK] No missing Exp4 ablation checkpoints."
  echo "============================================================"
  cat configs/eval/exp4_model_registry_summary.md
  exit 0
fi

echo "============================================================"
echo "[Exp4][Train Missing Ablations]"
echo "SKIP_EXISTING=$SKIP_EXISTING"
echo "DRY_RUN=$DRY_RUN"
echo "Configs:"
printf '  %s\n' "${CFG_ARRAY[@]}"
echo "============================================================"

for cfg in "${CFG_ARRAY[@]}"; do
  cfg="$(echo "$cfg" | xargs)"
  [ -z "$cfg" ] && continue

  if [ ! -f "$cfg" ]; then
    echo "[ERROR] missing config file: $cfg"
    exit 1
  fi

  label="$(label_from_config "$cfg")"

  refresh_registry

  if [ "$SKIP_EXISTING" = "1" ] && checkpoint_exists_for_label "$label"; then
    echo "[SKIP] checkpoint already registered for $label"
    continue
  fi

  echo "============================================================"
  echo "[Exp4][Train] label=$label"
  echo "config=$cfg"
  echo "============================================================"

  if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY_RUN] EXPERIMENT_CONFIG=$cfg bash train.sh"
  else
    EXPERIMENT_CONFIG="$cfg" bash train.sh
  fi

  refresh_registry
done

echo "============================================================"
echo "[OK] Exp4 training pass completed"
echo "============================================================"
cat configs/eval/exp4_model_registry_summary.md
