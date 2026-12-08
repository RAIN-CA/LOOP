# LOOP — Predict Before You Step

**Auditable occupancy forecasting for dynamic obstacle avoidance under sparse guidance, on a Unitree Go2.**
Code name of this repository: **HiSAF** (the project's working title; the Python package is still `hisaf`).

> **Paper:** *Predict Before You Step: Auditable Occupancy Forecasting for Dynamic Obstacle Avoidance under Sparse Guidance*
> Yuhui Mao, Fen Liu, Shenghai Yuan, Tianxin Hu, Ruimeng Liu, Rong Su
> arXiv:2609.25969 [cs.RO], September 2026 — [abstract](https://arxiv.org/abs/2609.25969) · [PDF](https://arxiv.org/pdf/2609.25969)

LOOP is a 50 Hz local-avoidance adapter for a legged robot that only sees moving obstacles through partial,
fast-changing LiDAR returns and only receives a sparse goal direction. A recurrent predictor warps the current
bird's-eye occupancy map with a learned flow field and visibility gates to forecast occupancy about one second
ahead; the forecast drives the selection of a discrete velocity command that is executed by a frozen Go2
locomotion policy. In Isaac Lab the paper reports 57.1 % head-on success at obstacle speeds of 2.5–3.2 m/s
(+8.2 points over a retrained reactive baseline), and on the real Go2 the adapter runs at 14.5 ms per step and
completed all 16 crossing trials without a collision. See the paper for the full method and numbers.

This repository contains the simulation side: the Isaac Lab environment, the LOOP model and its training
pipeline, the evaluation matrices and baselines used in the paper, the released checkpoints, and a script that
records a rollout video through the Isaac Sim viewport camera.

---

## Contents

1. [What is in the repository](#what-is-in-the-repository)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Configuration](#configuration)
5. [Quick start: smoke test and video](#quick-start-smoke-test-and-video)
6. [Evaluation](#evaluation)
7. [Training](#training)
8. [Tasks, scenarios and overrides](#tasks-scenarios-and-overrides)
9. [Released checkpoints](#released-checkpoints)
10. [Isaac Lab 3.0 notes](#isaac-lab-30-notes)
11. [Repository layout](#repository-layout)
12. [Citation](#citation)

---

## What is in the repository

* **Environment** — an Isaac Lab `DirectRLEnv` (`source/hisaf/hisaf/tasks/direct/go2_avoidance/`) in which a
  Unitree Go2 must reach a goal on a road while a dynamic obstacle (plus grey "distractor" cylinders on the
  shoulders) crosses its path. Physics runs at 200 Hz (PhysX), the adapter at 50 Hz (`decimation = 4`), an
  episode lasts 18 s (900 adapter steps).
* **Perception (the "V8" stack)** — a 360° ray-cast LiDAR (3 rings at −3°/0°/+3°, 360 beams, 6 m range,
  `MultiMeshRayCaster`) is rasterised into a ±4 m, 32×32 floating-point BEV; a recurrent occupancy forecaster
  (flow-warp advection + visibility gating, 16×16 flow field, rollout every 10 steps) produces the forecasts
  consumed by the policy. During training the observation also carries an "oracle tail" used only to supervise
  the BEV predictor (`HISAF_BEV_SUP*`); the policy never reads it.
* **Action** — one of 3×3 discrete velocity commands, `vx ∈ {−2, 0, 2}` m/s × `vy ∈ {−0.8, 0, 0.8}` m/s, with
  the yaw rate derived from the goal heading. The command is tracked by a frozen Go2 flat-terrain locomotion
  policy (TorchScript) through the official Isaac Lab joint-position action bridge; the locomotion prior is
  never fine-tuned.
* **Learning** — PPO with skrl 1.4.3 (`scripts/skrl/train_bevsup.py`), the HiSAF model registry
  (`hisaf/learning/models`, model type `v8_full` for LOOP), BEV-supervision patch, and the RSL-RL curriculum
  used to train the locomotion prior (`scripts/hisaf/train_loco_curriculum.sh`).
* **Evaluation** — scenario matrices (`scripts/hisaf/run_v8_matrix_x.sh`), baselines
  (`scripts/hisaf/run_baseline_matrix.sh`: no adapter, APF, VO, a REASAN-style retrained ray policy, and a
  reach-avoid filter), per-episode metrics as JSON.
* **Video** — `scripts/skrl/record.py` records a rollout of any checkpoint to MP4 through the Isaac Sim viewport
  camera (Isaac Lab 3.0 `VideoRecorderCfg` + Kit visualizer that tracks the robot).
* **Released checkpoints** — `release/checkpoints/` (see [below](#released-checkpoints)).

## Requirements

| | |
|---|---|
| OS | Ubuntu 22.04 (tested); any Linux supported by Isaac Sim 6.1 should work |
| GPU | NVIDIA RTX-class GPU with a driver supported by Isaac Sim 6.1 (tested: RTX 3090 24 GB, driver 595) |
| Disk | ~40 GB for the Isaac Sim 6.1 wheels, the uv cache and the shader cache |
| Tools | `git`, [`uv`](https://docs.astral.sh/uv/) (installs the managed Python 3.12 itself), `ffmpeg` is **not** needed (videos are written with moviepy/imageio-ffmpeg) |
| Network | needed once, to download the wheels (~10–20 GB) and, unless you have a local asset pack, to stream the Isaac Sim assets |

Pinned software stack (built by the install script, nothing has to be installed by hand):

| Component | Version |
|---|---|
| Isaac Lab | 3.0.0, commit `91a0906f93802eb859192dcb0bca879f891e92d6` (checked out to `third_party/IsaacLab`) |
| Isaac Sim | 6.1.0.0 (pip, `isaacsim[all,extscache]`) |
| Python / PyTorch | 3.12 (uv-managed) / 2.11 + CUDA 12.8 |
| skrl | **1.4.3** (pinned; the checkpoints and the BEV-supervision patch depend on its internals) |
| rsl-rl-lib | 5.4.1 (locomotion prior only) |
| warp / newton | 1.16.0 / 1.5.2 |

Running the scripts accepts the Isaac Sim EULA on your behalf (`OMNI_KIT_ACCEPT_EULA=YES`).

## Installation

```bash
git clone https://github.com/RAIN-CA/HiSAF.git
cd HiSAF
bash scripts/setup/01_setup_isaaclab3_env.sh
```

The script is idempotent and runs five steps (select a subset with `STEPS="..."`):

| step | what it does |
|---|---|
| `clone` | shallow-fetches Isaac Lab at the pinned commit into `third_party/IsaacLab` |
| `sync`  | `uv sync --extra isaacsim --extra video` inside that checkout → `third_party/IsaacLab/.venv` (Isaac Sim 6.1, Isaac Lab, torch, moviepy) |
| `pin`   | `uv pip install skrl==1.4.3 pandas pyyaml toml` into the same venv (outside `uv.lock`, on purpose) |
| `hisaf` | `uv pip install -e source/hisaf` (registers the `isaaclab.tasks` entry point) |
| `check` | prints the versions, imports `hisaf.tasks` without Kit, lists the registered tasks, checks the locomotion prior path |

It also writes `hisaf_paths.env` from the example if the file does not exist yet, and logs to
`<HISAF_LOG_ROOT>/setup/01_setup_isaaclab3_env_<stamp>.log`. The first run takes a while (wheel download); a
re-run with a warm uv cache finishes in under a minute.

> **Do not run `uv sync` or `uv run` inside `third_party/IsaacLab` afterwards.** uv performs an exact sync and
> would remove skrl 1.4.3 and the `hisaf` package again. If that happened, run
> `STEPS="pin hisaf check" bash scripts/setup/01_setup_isaaclab3_env.sh`.

**Isaac Sim assets.** Assets stream from NVIDIA's servers by default. With a local asset pack set
`ISAACSIM_ASSET_ROOT=/path/to/Assets/Isaac/6.1` (the scripts auto-detect
`/mnt/ssd1/isaacsim-assets/Assets/Isaac/6.1`); the Go2 USD and the ground plane are then read from disk.

## Configuration

All scripts start by sourcing `scripts/hisaf/_hisaf_bootstrap.sh`, which reads **`hisaf_paths.env`** at the
repository root (copy `hisaf_paths.env.example` if you want to edit it by hand; environment variables with
the same names take precedence):

```bash
HISAF_ROOT=/abs/path/to/HiSAF                          # repository root
ISAACLAB_ROOT=/abs/path/to/HiSAF/third_party/IsaacLab  # Isaac Lab checkout that owns the uv .venv
LOCOMOTION_POLICY_REL=release/checkpoints/locomotion/policy.pt   # frozen Go2 locomotion prior, relative to HISAF_ROOT
```

The bootstrap then exports `HISAF_PY=${ISAACLAB_ROOT}/.venv/bin/python` (the interpreter every script uses),
the EULA variables and `ISAACSIM_ASSET_ROOT` when a local pack is present, and `cd`s into `HISAF_ROOT`.
To call a Python entry point yourself, run it from the repository root with the venv interpreter and the EULA
accepted (the wrappers do both for you):

```bash
export OMNI_KIT_ACCEPT_EULA=YES
PY=third_party/IsaacLab/.venv/bin/python        # or: source third_party/IsaacLab/.venv/bin/activate
$PY scripts/skrl/record.py --help
```

Other knobs:

* `HISAF_LOG_ROOT` — where the `scripts/setup/*` wrappers write their logs
  (default `/mnt/ssd2/HiSAF/logs` when that disk exists, otherwise `<repo>/logs`).
* Training/eval runs log under `logs/` and write results under `outputs/`; both are git-ignored.
* The V8 runtime contract (BEV window, flow grid, probe speeds, …) is a set of `HISAF_*` environment variables.
  `scripts/hisaf/run_v8_matrix_x.sh::set_v8_env` is the reference; `scripts/skrl/record.py` applies the same
  defaults itself, so a plain `record.py --checkpoint …` already runs the paper configuration.

## Quick start: smoke test and video

**1. Smoke test** (a 300-step headless rollout of the released adapter with 4 environments, then a 150-step
test recording; ~4 minutes on a 3090, the first run adds a one-off RTX shader-cache build):

```bash
bash scripts/setup/02_smoke_play.sh            # STEPS=600 NUM_ENVS=8 PHASES="play" … to vary
```

A healthy log (`<HISAF_LOG_ROOT>/smoke/02_smoke_play_<stamp>.log`) has no `Traceback`, shows
`[HiSAF] locomotion adapter loaded: mode=official_jit`, reaches `Reached HISAF_PLAY_MAX_STEPS`, and ends with
`[record][OK] …/play_0000.mp4`. Kit's own log is copied next to it (`*_kit.log`).

**2. Record a video of a checkpoint** — the one positional argument is the checkpoint path:

```bash
bash scripts/setup/03_record_video.sh release/checkpoints/loop_seed43/agent_320000_final.pt
# -> outputs/videos/<stamp>_scn16/play_0000.mp4   (1280x720, 50 fps, 18 s = one episode)
#    outputs/videos/<stamp>_scn16/record_meta.json
```

| variable | default | meaning |
|---|---|---|
| `SCENARIO` | `16` | 16 diagonal crossing, 17 head-on, 18 curved, 19 occluded, 9/10 multi-obstacle, 20 gate |
| `VIDEO_LENGTH` | `900` | recorded adapter steps (50 Hz) |
| `NUM_ENVS` | `1` | parallel environments (the camera follows env 0) |
| `SEED` | `42` | environment / agent seed |
| `MODEL_TYPE` | `v8_full` | HiSAF model-registry type of the checkpoint |
| `OUTPUT_DIR` | `outputs/videos/<stamp>_scn<N>` | where the MP4 goes |
| `WIDTH`, `HEIGHT`, `FPS` | `1280`, `720`, auto (50) | video format |
| `GUI` | `0` | `1` also opens the Kit viewport (`--viz kit`) while recording |
| `EXTRA` | — | extra `record.py` flags, e.g. `EXTRA="--fixed_camera --no_distractors"` |

The wrapper is a thin layer over the Python entry point, which can be used directly (`$PY` as in
[Configuration](#configuration)):

```bash
$PY scripts/skrl/record.py --checkpoint release/checkpoints/loop_seed43/agent_320000_final.pt \
    --scenario 17 --video_length 600 --eye -3.2 -3.0 2.2 --lookat 1.2 0.0 0.25 --speed_min 0.9 --speed_max 1.9
$PY scripts/skrl/record.py --help
```

`record.py` follows the Isaac Lab 3.0 recipe: it attaches a `KitVisualizerCfg` whose camera tracks the robot
(`origin_type="asset"`) and a `VideoRecorderCfg(source="visualizer:kit")` to the environment config, runs
headless with the off-screen renderer enabled, and the recorder writes the clip after `video_length` steps.
Any extra `key=value` arguments are passed to Hydra as environment overrides.

## Evaluation

The paper's behaviour matrix (success / collision / out-of-road / fall / timeout rates per scenario, three
evaluation seeds, 1024 environments, obstacle speeds 0.9–1.9 m/s, distractors on):

```bash
MODEL=v8full SEED_TRAIN=43 CKPT_OVERRIDE=release/checkpoints/loop_seed43/agent_320000_final.pt \
SCENARIOS="16 17 18" SEEDS="42 43 44" bash scripts/hisaf/run_v8_matrix_x.sh
```

| variable | default | meaning |
|---|---|---|
| `MODEL` | `v8full` | `v8full` / `v8godview` / `v8norisk` / `v8noroll` (checkpoint is looked up under `outputs/paper_results/<model>_seed<SEED_TRAIN>/` unless `CKPT_OVERRIDE` is given) |
| `SCENARIOS`, `SEEDS` | `16 17 18`, `42 43 44` | evaluation scenarios and seeds |
| `NUM_ENVS`, `STEPS`, `TARGET_EP` | `1024`, `800`, `3000` | parallel envs, max steps per run, episodes to collect |
| `SPEED_MIN`, `SPEED_MAX` | `0.90`, `1.90` | obstacle speed band [m/s] |
| `ACTION_HOLD` | `1` | adapter action hold (steps) |
| `EXTRA_HYDRA`, `TAG`, `OUT_ROOT` | — | extra overrides, output name suffix, output root (`outputs/v8_eval`) |

Results land in `outputs/v8_eval/<model>_<tag>_matrix_<stamp>/{json,logs}/`; each JSON holds the episode
counters (`done_count`, `success_count`, `collision_count`, `out_of_road_count`, `fall_count`,
`timeout_count`), the corresponding `*_rate_per_done` rates, time-to-goal and command statistics, and the
script prints the aggregated success/collision table at the end. Baselines use the same protocol:

```bash
MODEL=noadapter bash scripts/hisaf/run_baseline_matrix.sh     # noadapter | apf | vo | reasan | c2ray | absray
```

Underneath, one matrix cell is

```bash
$PY scripts/skrl/eval_bevsup.py --task Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17OracleV8-Direct-v0 \
    --num_envs 1024 --checkpoint <ckpt> --steps 800 --action_hold 1 --seed 42 --target_episodes 3000 \
    --output_json out.json env.force_scenario=17 env.dynamic_obstacle_min_speed=0.9 \
    env.dynamic_obstacle_max_speed=1.9 env.distractor_enabled=true
```

(`eval_bevsup.py` registers the model types and delegates to `scripts/skrl/eval.py`; run it with the
`set_v8_env` variables exported.)

## Training

**Adapter (LOOP / V8).** 10 000 PPO iterations on 1024 environments, scenario mix 1–8, 15, 16, with BEV
supervision; the final checkpoint is archived automatically:

```bash
bash scripts/hisaf/train_v8_seed42.sh                        # QUEUE="v8full:42"  (model:seed pairs)
QUEUE="v8full:43 v8noroll:42" bash scripts/hisaf/train_v8_seed42.sh
MAXIT=20 ARCHIVE=0 bash scripts/hisaf/train_v8_seed42.sh     # 20-iteration smoke run, nothing archived
```

* run directory: `logs/skrl/hisaf_go2_avoidance_direct/<date>_ppo_torch_v8_<model>_s<seed>/` (TensorBoard logs,
  `checkpoints/agent_<step>.pt`, `best_agent.pt`)
* archive: `outputs/paper_results/v8_<model>_seed<seed>/checkpoints/agent_320000_final.pt`
  (this is what the evaluation scripts expect; `release/checkpoints/loop_seed43/` is one of them)
* model variants: `v8full` (LOOP), `v8godview` (ground-truth BEV instead of LiDAR), `v8norisk` (zero risk
  token), `v8noroll` (no predictive rollout)
* training entry point: `scripts/skrl/train_bevsup.py --task Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8-Direct-v0
  --num_envs 1024 --max_iterations 10000 --seed <s> [env.* overrides]`

**Locomotion prior (optional — a trained copy is released).** RSL-RL flat-terrain Go2 velocity tracking,
trained as a 1 → 2 m/s command-speed curriculum through the Isaac Lab 3.0 unified CLI:

```bash
bash scripts/hisaf/train_loco_curriculum.sh        # STAGES="1 2 3" ITERS=3000 NUM_ENVS=4096 SEED=42
bash scripts/hisaf/play_loco.sh 16 2               # play the newest run (HEADLESS=1 for a load check)
```

The unified play also exports the policy to TorchScript next to the checkpoint (`exported/policy.pt`); point
`LOCOMOTION_POLICY_REL` at that file to use it as the prior.

## Tasks, scenarios and overrides

Task ids are registered by `import hisaf.tasks` (also exposed to the `isaaclab` CLI through the
`isaaclab.tasks` entry point). The ones used by LOOP:

| task id | use |
|---|---|
| `Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8-Direct-v0` | training task (scenario mix) |
| `Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{9,10,16,17,18,19,20}OracleV8-Direct-v0` | single-scenario evaluation tasks |
| `Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8Godview-Direct-v0` (+ `Scn*`) | ground-truth-BEV ablation |
| `Isaac-HiSAF-Go2-Flat-Locomotion-Basic-{1,2,3}ms-v0` / `-Play-v0` | locomotion prior (RSL-RL) |

Scenario ids: **16** diagonal crossing (in distribution), **17** head-on (out of distribution along the motion
axis), **18** curved obstacle path (out-of-distribution dynamics), **19** occluded approach, **9/10**
multi-obstacle, **20** gate; scenarios 1–8 and 15 are the remaining training patterns.

Frequently used Hydra overrides (append `key=value` to any entry point):
`env.force_scenario=<id>`, `env.dynamic_obstacle_min_speed=0.9`, `env.dynamic_obstacle_max_speed=1.9`,
`env.distractor_enabled=true`, `env.max_command_vx=2.0`.

## Released checkpoints

| file | description |
|---|---|
| `release/checkpoints/loop_seed43/agent_320000_final.pt` | LOOP adapter (`v8_full`), training seed 43, final checkpoint of the 10 000-iteration run |
| `release/checkpoints/locomotion/policy.pt` | frozen Go2 flat-terrain locomotion prior (TorchScript, 48-d observation → 12 joint targets) |
| `release/checkpoints/MD5SUMS.txt` | checksums |

The paper reports five training seeds; the other seeds differ only in the RNG seed.

## Isaac Lab 3.0 notes

The code was originally written for Isaac Lab 2.3 and was ported to Isaac Lab 3.0 / Isaac Sim 6.1 in
December 2026. Things that behave differently from the 2.x days:

* **Headless is the default.** There is no `--headless` flag any more; open the viewport with `--viz kit`
  (`play.sh … gui`, `GUI=1 bash scripts/setup/03_record_video.sh`). Old `--headless` / `--enable_cameras`
  arguments are stripped with a notice.
* **One environment, driven by uv.** Everything runs with `third_party/IsaacLab/.venv/bin/python`
  (`$HISAF_PY`); `isaaclab.sh -p` is deprecated upstream and is no longer used here.
* **Prim-path expressions are whole-path regexes** (`env_[^/]+`, not `env_.*`).
* **HiSAF task configs live next to the environment classes**, which import sensor runtime classes. Any new
  script must therefore create the `AppLauncher` *before* importing `hisaf.tasks` or resolving a task config
  (see `scripts/skrl/play.py` / `record.py`); the upstream "resolve config, then launch" pattern does not apply.
* A first run that renders (recording, cameras) spends a few minutes building the RTX shader cache; later runs
  start in seconds. The warning `Host Newton-actuator CUDA graph capture failed; using eager execution` is
  emitted by Isaac Lab for the DC-motor actuator and is harmless.
* `scripts/skrl/play.py`, `eval.py`, `train.py`, `train_bevsup.py` and the shell wrappers in the repository
  root (`play.sh`, `eval.sh`, `train.sh`, …) predate V8 and default to the earlier model generations; the LOOP
  entry points are the ones documented above.

## Repository layout

```
hisaf_paths.env(.example)        machine-local paths (see Configuration)
scripts/setup/                   01 install, 02 smoke test, 03 record video
scripts/skrl/                    record.py, play.py, eval.py / eval_bevsup.py, train.py / train_bevsup.py
scripts/rsl_rl/                  locomotion-prior train/play shims over the Isaac Lab 3.0 unified CLI
scripts/hisaf/                   experiment drivers (run_v8_matrix_x.sh, run_baseline_matrix.sh,
                                 train_v8_seed42.sh, train_loco_curriculum.sh, …) and analysis tools
source/hisaf/hisaf/
  tasks/direct/go2_avoidance/    the avoidance environment, V8 env/cfgs, rewards, metrics, agent yaml
  tasks/manager_based/           Go2 flat locomotion tasks (RSL-RL)
  perception/                    V8 LiDAR → BEV pipeline
  learning/models/               model registry (v8_full, ablations, baselines)
  locomotion/                    Go2 locomotion bridge (official JointPositionAction reproduction)
  sensor/                        MultiMeshRayCaster variants
  baselines/, reasan_compat/     APF / VO / ray-policy baselines, REASAN-compatible environment
  compat/                        Isaac Lab 3.0 helpers (quaternions, launcher flags, video recording)
release/checkpoints/             released adapter + locomotion prior
configs/                         experiment yaml / registries used by the earlier model generations
third_party/IsaacLab/            pinned Isaac Lab checkout + uv .venv (created by the install script, git-ignored)
```

## Citation

```bibtex
@article{mao2026predict,
  title   = {Predict Before You Step: Auditable Occupancy Forecasting for Dynamic Obstacle Avoidance under Sparse Guidance},
  author  = {Mao, Yuhui and Liu, Fen and Yuan, Shenghai and Hu, Tianxin and Liu, Ruimeng and Su, Rong},
  journal = {arXiv preprint arXiv:2609.25969},
  year    = {2026}
}
```
