#!/usr/bin/env bash
# HiSAF / LOOP -- build the Isaac Lab 3.0 + Isaac Sim 6.1 environment (uv, Python 3.12).
#
# Mirrors isaac_env.md "路线 B": one project-local Isaac Lab checkout + its own .venv.
#   - Isaac Lab commit 91a0906f (= the IsaacLab submodule of IsaacLab-Arena 0.3.1 that already
#     runs on this machine): VERSION 3.0.0, isaaclab 17.0.2, isaacsim[all,extscache]==6.1.0.0,
#     torch 2.11.0+cu128, newton 1.5.2, warp 1.16.0, rsl-rl-lib 5.4.1.
#   - skrl is pinned to 1.4.3 (the version the paper code / checkpoints were written against);
#     it is installed AFTER `uv sync`, because Isaac Lab's skrl extra would pull skrl>=2.1.
#   - the hisaf package is installed editable into the same .venv.
#
# Usage (run from anywhere):
#   bash /home/dion/workplace/HiSAF/hisaf/scripts/setup/01_setup_isaaclab3_env.sh
#   STEPS="check" bash .../01_setup_isaaclab3_env.sh            # only re-run the checks
#   STEPS="pin hisaf check" bash .../01_setup_isaaclab3_env.sh  # after an accidental `uv sync`
#
# Env-var parameters:
#   STEPS            default "clone sync pin hisaf check"
#   ISAACLAB_COMMIT  default 91a0906f93802eb859192dcb0bca879f891e92d6
#   UV               default /home/dion/.local/bin/uv
#
# IMPORTANT: never run `uv sync` / `uv run` inside third_party/IsaacLab afterwards by hand --
# an exact sync removes everything that is not in uv.lock (skrl 1.4.3 and hisaf). If that
# happens, re-run this script with STEPS="pin hisaf check".
#
# Log: /mnt/ssd2/HiSAF/logs/setup/01_setup_isaaclab3_env_<stamp>.log
set -uo pipefail

HISAF_ROOT=/home/dion/workplace/HiSAF/hisaf
ISAACLAB_DIR="$HISAF_ROOT/third_party/IsaacLab"
ISAACLAB_REPO=https://github.com/isaac-sim/IsaacLab.git
ISAACLAB_COMMIT="${ISAACLAB_COMMIT:-91a0906f93802eb859192dcb0bca879f891e92d6}"
UV="${UV:-/home/dion/.local/bin/uv}"
STEPS="${STEPS:-clone sync pin hisaf check}"
LOG_DIR=/mnt/ssd2/HiSAF/logs/setup
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/01_setup_isaaclab3_env_${STAMP}.log"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG") 2>&1

export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
# Same guard as ~/.bashrc: only point Kit at the local asset pack when it exists.
if [ -z "${ISAACSIM_ASSET_ROOT:-}" ] && [ -d /mnt/ssd1/isaacsim-assets/Assets/Isaac/6.1/Isaac ]; then
  export ISAACSIM_ASSET_ROOT=/mnt/ssd1/isaacsim-assets/Assets/Isaac/6.1
fi

echo "===== HiSAF Isaac Lab 3.0 env setup  $(date)  steps=[$STEPS] ====="
echo "HISAF_ROOT=$HISAF_ROOT"
echo "ISAACLAB_DIR=$ISAACLAB_DIR  commit=$ISAACLAB_COMMIT"
echo "UV=$UV  ISAACSIM_ASSET_ROOT=${ISAACSIM_ASSET_ROOT:-<unset>}"
echo "LOG=$LOG"
FAILED=0

step_enabled() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

# ---------------------------------------------------------------- clone
if step_enabled clone; then
  echo "----- [clone] Isaac Lab @ $ISAACLAB_COMMIT -----"
  if [ -f "$ISAACLAB_DIR/VERSION" ]; then
    cur="$(git -C "$ISAACLAB_DIR" rev-parse HEAD 2>/dev/null || echo none)"
    echo "[clone] existing checkout HEAD=$cur VERSION=$(cat "$ISAACLAB_DIR/VERSION")"
    if [ "$cur" != "$ISAACLAB_COMMIT" ]; then
      echo "[clone][WARN] HEAD differs from the pinned commit; fetching the pinned commit"
      git -C "$ISAACLAB_DIR" fetch --depth 1 origin "$ISAACLAB_COMMIT" && git -C "$ISAACLAB_DIR" checkout -q "$ISAACLAB_COMMIT" || { echo "[clone][FAIL] checkout"; FAILED=1; }
    fi
  else
    mkdir -p "$ISAACLAB_DIR"
    ( cd "$ISAACLAB_DIR" \
      && git init -q \
      && git remote add origin "$ISAACLAB_REPO" \
      && git fetch --depth 1 origin "$ISAACLAB_COMMIT" \
      && git checkout -q FETCH_HEAD ) || { echo "[clone][FAIL] git fetch/checkout"; FAILED=1; }
  fi
  if [ -f "$ISAACLAB_DIR/VERSION" ]; then
    echo "[clone][OK] VERSION=$(cat "$ISAACLAB_DIR/VERSION") HEAD=$(git -C "$ISAACLAB_DIR" rev-parse --short HEAD)"
    grep -n 'isaacsim\[all,extscache\]==' "$ISAACLAB_DIR/pyproject.toml" | head -1
  fi
fi

# ---------------------------------------------------------------- sync
if step_enabled sync && [ "$FAILED" -eq 0 ]; then
  echo "----- [sync] uv sync --extra isaacsim --extra video  (first run downloads ~10-20 GB of wheels; ~8 min with a warm cache) -----"
  [ -x "$UV" ] || { echo "[sync][FAIL] uv not found at $UV"; FAILED=1; }
  if [ "$FAILED" -eq 0 ]; then
    T0=$SECONDS
    # --extra video = moviepy (+ imageio-ffmpeg), which VideoRecorderCfg needs to write mp4 clips.
    ( cd "$ISAACLAB_DIR" && "$UV" sync --extra isaacsim --extra video ) || { echo "[sync][FAIL] uv sync (rc=$?)"; FAILED=1; }
    echo "[sync] wall=$((SECONDS-T0))s"
    [ -x "$ISAACLAB_DIR/.venv/bin/python" ] && echo "[sync][OK] $ISAACLAB_DIR/.venv/bin/python -> $("$ISAACLAB_DIR/.venv/bin/python" --version)"
  fi
fi

# ---------------------------------------------------------------- pin (skrl 1.4.3)
if step_enabled pin && [ "$FAILED" -eq 0 ]; then
  echo "----- [pin] skrl==1.4.3 (+ pandas/pyyaml/toml used by the analysis scripts) into the venv (outside uv.lock on purpose) -----"
  "$UV" pip install --python "$ISAACLAB_DIR/.venv/bin/python" "skrl==1.4.3" pandas pyyaml toml \
    || { echo "[pin][FAIL] skrl install"; FAILED=1; }
fi

# ---------------------------------------------------------------- hisaf package
if step_enabled hisaf && [ "$FAILED" -eq 0 ]; then
  echo "----- [hisaf] editable install of $HISAF_ROOT/source/hisaf -----"
  "$UV" pip install --python "$ISAACLAB_DIR/.venv/bin/python" -e "$HISAF_ROOT/source/hisaf" \
    || { echo "[hisaf][FAIL] pip install -e"; FAILED=1; }
fi

# ---------------------------------------------------------------- check
if step_enabled check; then
  echo "----- [check] versions + pre-Kit import of hisaf.tasks -----"
  PY="$ISAACLAB_DIR/.venv/bin/python"
  if [ ! -x "$PY" ]; then
    echo "[check][FAIL] venv python missing: $PY"; FAILED=1
  else
    "$PY" - <<'PYCHECK' || FAILED=1
import importlib.metadata as m, sys
import torch
want = {"isaacsim": "6.1.0.0", "isaaclab": "17.0.2", "skrl": "1.4.3"}
ok = True
for p in ("isaacsim", "isaaclab", "isaaclab_rl", "isaaclab_tasks", "isaaclab_assets", "isaaclab_visualizers", "skrl", "rsl-rl-lib", "newton", "warp-lang", "gymnasium", "moviepy", "imageio-ffmpeg", "pandas", "hisaf"):
    try:
        v = m.version(p)
    except Exception as e:
        v = f"MISSING ({e.__class__.__name__})"; ok = False
    flag = ""
    if p in want and v != want[p]:
        flag = f"   <-- expected {want[p]}"; ok = False
    print(f"  {p:16s} {v}{flag}")
print(f"  torch            {torch.__version__} cuda={torch.version.cuda} cuda_available={torch.cuda.is_available()}")
if torch.version.cuda != "12.8":
    print("  [WARN] torch CUDA is not 12.8 -- a later install replaced torch; re-run STEPS='sync pin hisaf check'")
# Isaac Lab 3.0 resolves task configs BEFORE Kit starts, so this import must work without a SimulationApp.
import gymnasium as gym
import hisaf.tasks  # noqa: F401
ids = sorted(k for k in gym.registry.keys() if "HiSAF" in k)
print(f"  hisaf tasks registered: {len(ids)} (e.g. {ids[0] if ids else '-'})")
eps = [e.value for e in m.entry_points(group="isaaclab.tasks") if e.name == "hisaf"]
print(f"  isaaclab.tasks entry point: {eps or 'MISSING (re-run STEPS=hisaf)'}")
from hisaf.paths import HISAF_ROOT, LOCOMOTION_POLICY_PATH
print(f"  HISAF_ROOT={HISAF_ROOT}")
print(f"  locomotion prior: {LOCOMOTION_POLICY_PATH} exists={LOCOMOTION_POLICY_PATH.exists()}")
sys.exit(0 if ok else 1)
PYCHECK
    echo "[check] pre-Kit import exit=$?"
  fi
fi

echo "===== done $(date)  FAILED=$FAILED ====="
echo "log: $LOG"
exit "$FAILED"
