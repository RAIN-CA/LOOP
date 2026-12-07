# HiSAF / LOOP shell bootstrap -- `source` this from any project script.
#
# 1. finds hisaf_paths.env upward from the *calling* script (independent of the caller's cwd),
# 2. exports HISAF_ROOT / ISAACLAB_ROOT / LOCOMOTION_POLICY_REL from it,
# 3. exports HISAF_PY, the python of the Isaac Lab 3.0 uv environment
#    (scripts/setup/01_setup_isaaclab3_env.sh builds it at ${ISAACLAB_ROOT}/.venv),
# 4. exports the Isaac Sim 6.x EULA / asset-root environment, and
# 5. cds into HISAF_ROOT.
#
# Isaac Lab 3.0 note: `isaaclab.sh -p` is deprecated and does not know about the uv .venv, so
# every script calls "${HISAF_PY}" directly. `--headless` is gone (headless is the default);
# a viewport is requested with `--viz kit`.

_hisaf_find_paths_env() {
  local dir
  dir="$(cd "$(dirname "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}")" && pwd)"
  while [ "$dir" != "/" ]; do
    if [ -f "$dir/hisaf_paths.env" ]; then
      echo "$dir/hisaf_paths.env"
      return 0
    fi
    dir="$(dirname "$dir")"
  done
  return 1
}

HISAF_PATHS_ENV="$(_hisaf_find_paths_env)"
if [ -z "${HISAF_PATHS_ENV}" ]; then
  echo "[ERROR] hisaf_paths.env not found (searched upward from script location)." >&2
  echo "        Copy hisaf_paths.env.example to hisaf_paths.env at the project root." >&2
  exit 1
fi
# shellcheck source=/dev/null
source "${HISAF_PATHS_ENV}"

if [ -z "${HISAF_ROOT:-}" ]; then
  echo "[ERROR] HISAF_ROOT not set after sourcing ${HISAF_PATHS_ENV}" >&2
  exit 1
fi

# Isaac Lab checkout that owns the python environment (default: project-local, see setup script).
ISAACLAB_ROOT="${ISAACLAB_ROOT:-${HISAF_ROOT}/third_party/IsaacLab}"
HISAF_PY="${HISAF_PY:-${ISAACLAB_ROOT}/.venv/bin/python}"
export HISAF_ROOT ISAACLAB_ROOT HISAF_PY
if [ -n "${LOCOMOTION_POLICY_REL:-}" ]; then export LOCOMOTION_POLICY_REL; fi

if [ ! -x "${HISAF_PY}" ]; then
  echo "[ERROR] Isaac Lab python not found: ${HISAF_PY}" >&2
  echo "        Build the environment first: bash ${HISAF_ROOT}/scripts/setup/01_setup_isaaclab3_env.sh" >&2
  exit 1
fi

# Isaac Sim 6.x (pip) is non-interactive only with the EULA accepted up front.
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
# Local asset pack (same guard as ~/.bashrc): only when it exists, never a hard dependency.
if [ -z "${ISAACSIM_ASSET_ROOT:-}" ] && [ -d /mnt/ssd1/isaacsim-assets/Assets/Isaac/6.1/Isaac ]; then
  export ISAACSIM_ASSET_ROOT=/mnt/ssd1/isaacsim-assets/Assets/Isaac/6.1
fi

cd "${HISAF_ROOT}"
