#!/usr/bin/env bash
# Go2 flat locomotion command-speed curriculum (1 -> 2 [-> 3] m/s), RSL-RL via the Isaac Lab 3.0
# unified CLI (`isaaclab train --rl_library rsl_rl`, wrapped by scripts/rsl_rl/*.py).
# Stage 1 trains from scratch; later stages warm-start POLICY weights and RESET the
# optimizer (policy-only wrapper => runner.load(..., load_optimizer=False)) -- this is
# what prevents the stage-transition blow-up. Self-collision is already enabled in the
# base env cfg, so every stage trains with it.
#
# Isaac Lab 3.0: `--resume --load_run <run>` became `--checkpoint <run_dir|file|latest|best>`;
# a run directory resolves to its newest model_*.pt (agent cfg load_checkpoint pattern).
# Headless is the default (no --headless flag any more).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_hisaf_bootstrap.sh"   # cds into HISAF_ROOT

ITERS="${ITERS:-3000}"       # per-stage iterations (prev recipe: 2000; upper option: 5000)
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-42}"
STAGES="${STAGES:-1 2}"      # m/s stages; set STAGES="1 2 3" to also train 3 m/s
EXP="hisaf_go2_flat_locomotion_basic"
LOGDIR="logs/rsl_rl/${EXP}"
REG="scripts/rsl_rl/train_with_hisaf_tasks.py"
POL="scripts/rsl_rl/train_with_hisaf_tasks_policy_only.py"

newest_run() {
  local d
  d="$(find "${LOGDIR}" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null \
        | sort -nr | head -n1 | cut -d' ' -f2-)"
  [ -n "${d:-}" ] && basename "${d}" || true
}

prev=""
for S in ${STAGES}; do
  TASK="Isaac-HiSAF-Go2-Flat-Locomotion-Basic-${S}ms-v0"
  echo "==== [CURRICULUM] stage ${S} m/s | task=${TASK} | iters=${ITERS} ===="
  if [ -z "${prev}" ]; then
    "${HISAF_PY}" "${REG}" --task "${TASK}" --num_envs "${NUM_ENVS}" \
      --max_iterations "${ITERS}" --seed "${SEED}"
  else
    "${HISAF_PY}" "${POL}" --task "${TASK}" --num_envs "${NUM_ENVS}" \
      --max_iterations "${ITERS}" --seed "${SEED}" \
      --checkpoint "$(readlink -f "${LOGDIR}/${prev}")"
  fi
  prev="$(newest_run)"
  echo "==== [CURRICULUM] stage ${S} m/s done | run=${prev} ===="
done
echo "==== [CURRICULUM] ALL DONE | final run dir = ${LOGDIR}/${prev} ===="
