"""Record a LOOP / HiSAF policy rollout to an mp4 through the Isaac Sim viewport camera.

Isaac Lab 3.0 recipe (docs/source/features/record_video.rst, migration guide "Video Recording",
scripts/tutorials/07_visualizers/run_video_recording.py of the pinned checkout):

    1. start the simulator FIRST (``AppLauncher``, headless + cameras enabled unless ``--viz kit``);
    2. resolve the task config (``resolve_task_config``);
    3. put a Kit visualizer on ``env_cfg.sim.visualizer_cfgs`` (headless unless ``--viz kit``),
       with the viewport camera tracking the robot (``origin_type="asset"``);
    4. put one ``VideoRecorderCfg(source="visualizer:kit")`` on ``env_cfg.video_recorders``;
    5. ``gym.make`` -> step the policy; the recorder writes ``<output_dir>/<prefix>_0000.mp4``
       after ``video_length`` steps.

Why the simulator starts before the config is resolved (unlike the official ``launch_simulation``
recipe): HiSAF's task configs live in the same modules as the environment classes, which import
runtime sensor classes (``Camera``, ``MultiMeshRayCaster``) and therefore ``pxr``. Importing the
pip ``usd-core`` ``pxr`` before Kit starts breaks every Kit USD extension ("extension class wrapper
for base class ... TfNotice has not been created yet"), so the config is only touched once Kit's
own ``pxr`` is on ``sys.path`` -- exactly like ``scripts/skrl/play.py``.

Usage (from the project root, with the project venv python):

    python scripts/skrl/record.py --checkpoint release/checkpoints/loop_seed43/agent_320000_final.pt
    python scripts/skrl/record.py --checkpoint <ckpt> --scenario 17 --video_length 600 --viz kit

Only ``--checkpoint`` is required; everything else defaults to the paper's V8 (LOOP) setting:
task Scn16 OracleV8, model ``v8_full``, obstacle speed band 0.9-1.9 m/s, distractors on.
Output: ``outputs/videos/<stamp>_<tag>/`` under the HiSAF project root (``--output_dir`` overrides).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# -- legacy 2.x launcher flags (--headless / --enable_cameras) are stripped before argparse ----------
from hisaf.compat import strip_legacy_launcher_flags  # noqa: E402  (torch-only import, pre-Kit safe)

sys.argv, _legacy_flags = strip_legacy_launcher_flags(sys.argv)

# -- V8 / LOOP runtime contract (same values as scripts/hisaf/run_v8_matrix_x.sh::set_v8_env) ---------
# Applied with setdefault so an explicit environment always wins.
_V8_ENV_DEFAULTS = {
    "HISAF_USE_TRANSFORMER_MODEL": "1",
    "HISAF_MODEL_GRID_SIZE": "32",
    "HISAF_YAW_CONTROL_MODE": "goal_heading",
    "HISAF_V5_DETACH_ROLLOUT": "0",
    "HISAF_V6_TOKEN_SOURCE": "learned",
    "HISAF_ROLLOUT_INTERVAL_STEPS": "10",
    "HISAF_V61_FLOW_GRID": "16",
    "HISAF_V61_MAX_DISP": "2.5",
    "HISAF_V6_PROBE_VX": "2.0",
    "HISAF_V6_PROBE_VY": "0.8",
    "HISAF_V6_RISK_RADIUS": "0.45",
    "HISAF_BEV_XMIN": "-4.0",
    "HISAF_BEV_XMAX": "4.0",
    "HISAF_BEV_YMIN": "-4.0",
    "HISAF_BEV_YMAX": "4.0",
    "HISAF_METRICS_ENABLE": "1",
    "HISAF_METRICS_CSV": "0",
    "HISAF_REWARD_ENV_CSV": "0",
    "HISAF_STRICT_LOCO_LOAD": "1",
    "HISAF_DIRECT_LOCO_CLAMP_ACTION": "0",
    "PYTHONUNBUFFERED": "1",
}

_SCENARIO_TASKS = {
    9: "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn9OracleV8-Direct-v0",
    10: "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn10OracleV8-Direct-v0",
    16: "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn16OracleV8-Direct-v0",
    17: "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn17OracleV8-Direct-v0",
    18: "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn18OracleV8-Direct-v0",
    19: "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn19OracleV8-Direct-v0",
    20: "Isaac-HiSAF-Go2-Avoidance-VelHist-Scn20OracleV8-Direct-v0",
}
_TRAIN_TASK_V8 = "Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8-Direct-v0"

parser = argparse.ArgumentParser(description="Record a LOOP/HiSAF skrl checkpoint rollout to mp4 (Isaac Lab 3.0).")
parser.add_argument("checkpoint_pos", nargs="?", default=None, metavar="CHECKPOINT", help="Path to the skrl agent checkpoint (.pt).")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to the skrl agent checkpoint (.pt); same as the positional argument.")
parser.add_argument("--task", type=str, default=None, help="Task id. Default: the V8 task for --scenario.")
parser.add_argument("--scenario", type=int, default=16, help="HiSAF scenario id (16 diagonal, 17 head-on, 18 curve, 19 occluded, 9/10 multi, 20 gate; others -> OracleV8 train task + env.force_scenario).")
parser.add_argument("--model_type", type=str, default="v8_full", help="HiSAF registry model type matching the checkpoint (HISAF_MODEL_TYPE).")
parser.add_argument("--num_envs", type=int, default=1, help="Parallel environments (the camera follows env 0).")
parser.add_argument("--seed", type=int, default=42, help="Environment / agent seed.")
parser.add_argument("--video_length", type=int, default=900, help="Recorded env steps (50 Hz; an episode is 18 s = 900 steps).")
parser.add_argument("--step_offset", type=int, default=5, help="Env steps skipped before recording so the RTX renderer has warmed up.")
parser.add_argument("--fps", type=int, default=None, help="mp4 frame rate (default: 1/step_dt = 50).")
parser.add_argument("--output_dir", type=str, default=None, help="Directory for the mp4 (default: <HISAF_ROOT>/outputs/videos/<stamp>_<tag>).")
parser.add_argument("--tag", type=str, default=None, help="Suffix for the default output directory (default: scn<N>).")
parser.add_argument("--prefix", type=str, default="play", help="mp4 filename prefix (<prefix>_0000.mp4).")
parser.add_argument("--width", type=int, default=1280, help="Video width (viewport render product).")
parser.add_argument("--height", type=int, default=720, help="Video height (viewport render product).")
parser.add_argument("--eye", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Camera eye offset from the tracked robot [m].")
parser.add_argument("--lookat", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Camera look-at offset from the tracked robot [m].")
parser.add_argument("--focal_length", type=float, default=18.0, help="Viewport camera focal length [mm].")
parser.add_argument("--fixed_camera", action="store_true", default=False, help="Keep the camera fixed at the env origin instead of following the robot.")
parser.add_argument("--speed_min", type=float, default=0.90, help="env.dynamic_obstacle_min_speed override (paper eval: 0.9).")
parser.add_argument("--speed_max", type=float, default=1.90, help="env.dynamic_obstacle_max_speed override (paper eval: 1.9).")
parser.add_argument("--no_distractors", action="store_true", default=False, help="Disable the grey shoulder distractor cylinders (paper eval: enabled).")
parser.add_argument("--real-time", dest="real_time", action="store_true", default=False, help="Sleep to real time between steps (only useful with --viz kit).")

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
for _k, _v in _V8_ENV_DEFAULTS.items():
    os.environ.setdefault(_k, _v)
if args_cli.model_type:
    os.environ["HISAF_MODEL_TYPE"] = args_cli.model_type
    os.environ["MODEL_TYPE"] = args_cli.model_type

# Launch decisions must be made before Kit starts: headless Kit capture needs the offscreen
# renderer (enable_cameras), and a Kit visualizer cfg alone would make AppLauncher open a window.
from hisaf.compat.video import cli_requests_kit_window  # noqa: E402  (torch-free, pre-Kit safe)

args_cli.enable_cameras = True
if not cli_requests_kit_window(args_cli):
    args_cli.headless = True
    os.environ["HEADLESS"] = "1"
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows (Kit is up, so the HiSAF env modules may import pxr/omni)."""

import gymnasium as gym  # noqa: E402
import skrl  # noqa: E402
import torch  # noqa: E402
from packaging import version  # noqa: E402

from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import hisaf.tasks  # noqa: F401, E402
from hisaf.compat.video import configure_video_recording, recorder_total_steps  # noqa: E402
from hisaf.learning.skrl_runner_patch import install_hisaf_registry_runner_patch  # noqa: E402
from hisaf.paths import HISAF_ROOT  # noqa: E402

SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    raise SystemExit(f"[HiSAF][record] skrl>={SKRL_VERSION} required, found {skrl.__version__}")


def _resolve_checkpoint(path: str | None) -> str:
    if not path:
        raise SystemExit("[HiSAF][record] a checkpoint path is required: record.py --checkpoint <agent.pt>")
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(path):
        cands = sorted(
            (os.path.join(path, f) for f in os.listdir(path) if f.endswith(".pt")),
            key=os.path.getmtime,
        )
        if not cands:
            raise SystemExit(f"[HiSAF][record] no .pt checkpoint inside directory {path}")
        path = cands[-1]
    if not os.path.isfile(path):
        raise SystemExit(f"[HiSAF][record] checkpoint not found: {path}")
    return path


def _hydra_overrides(args: argparse.Namespace, user_args: list[str], scenario_override: bool) -> list[str]:
    """Paper-eval scene overrides, without clobbering anything the user passed explicitly."""
    given = {a.split("=", 1)[0] for a in user_args if "=" in a and not a.startswith("-")}
    defaults = {
        "env.dynamic_obstacle_min_speed": f"{float(args.speed_min):.4f}",
        "env.dynamic_obstacle_max_speed": f"{float(args.speed_max):.4f}",
        "env.distractor_enabled": "false" if args.no_distractors else "true",
    }
    if scenario_override:
        defaults["env.force_scenario"] = str(int(args.scenario))
    extra = [f"{k}={v}" for k, v in defaults.items() if k not in given]
    return extra + list(user_args)


def main() -> int:
    checkpoint = _resolve_checkpoint(args_cli.checkpoint or args_cli.checkpoint_pos)
    scenario = int(args_cli.scenario)
    task = args_cli.task or _SCENARIO_TASKS.get(scenario, _TRAIN_TASK_V8)
    scenario_override = args_cli.task is None and scenario not in _SCENARIO_TASKS
    overrides = _hydra_overrides(args_cli, hydra_args, scenario_override)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag = args_cli.tag or f"scn{scenario}"
    output_dir = args_cli.output_dir or os.path.join(str(HISAF_ROOT), "outputs", "videos", f"{stamp}_{tag}")

    print("=" * 72)
    print("[HiSAF][record] checkpoint :", checkpoint)
    print("[HiSAF][record] task       :", task)
    print("[HiSAF][record] model_type :", os.environ.get("HISAF_MODEL_TYPE"))
    print("[HiSAF][record] overrides  :", overrides)
    print("[HiSAF][record] output_dir :", output_dir)
    print("=" * 72)

    # 1. task config (hydra overrides applied here, not via sys.argv)
    env_cfg, experiment_cfg = resolve_task_config(task, "skrl_cfg_entry_point", play_mode=False, overrides=overrides)
    env_cfg.scene.num_envs = int(args_cli.num_envs)
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    experiment_cfg["seed"] = int(args_cli.seed)
    env_cfg.seed = int(args_cli.seed)

    # 2./3. Kit viewport visualizer (robot-tracking camera) + VideoRecorderCfg
    video_kwargs = {}
    if args_cli.eye is not None:
        video_kwargs["eye"] = tuple(args_cli.eye)
    if args_cli.lookat is not None:
        video_kwargs["lookat"] = tuple(args_cli.lookat)
    configure_video_recording(
        env_cfg,
        args_cli,
        output_dir=output_dir,
        video_length=int(args_cli.video_length),
        fps=args_cli.fps,
        prefix=args_cli.prefix,
        step_offset=int(args_cli.step_offset),
        follow_robot=not args_cli.fixed_camera,
        env_index=0,
        width=int(args_cli.width),
        height=int(args_cli.height),
        focal_length=float(args_cli.focal_length),
        **video_kwargs,
    )
    total_steps = int(recorder_total_steps(env_cfg) or (args_cli.video_length + args_cli.step_offset)) + 2

    # 4. build env + agent on the running simulator, roll out
    from skrl.utils.runner.torch import Runner

    install_hisaf_registry_runner_patch(os.environ.get("HISAF_MODEL_TYPE"), tag="record")

    t_make = time.time()
    env = gym.make(task, cfg=env_cfg)
    print(f"[HiSAF][record] env created in {time.time() - t_make:.1f}s")
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt
    env = SkrlVecEnvWrapper(env, ml_framework="torch")

    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    runner = Runner(env, experiment_cfg)
    print(f"[HiSAF][record] loading checkpoint: {checkpoint}")
    runner.agent.load(checkpoint)
    runner.agent.set_running_mode("eval")

    obs, _ = env.reset()
    t0 = time.time()
    print(f"[HiSAF][record] rolling out {total_steps} env steps (dt={dt:.4f}s) ...")
    for step in range(total_steps):
        start = time.time()
        with torch.inference_mode():
            outputs = runner.agent.act(obs, timestep=0, timesteps=0)
            actions = outputs[-1].get("mean_actions", outputs[0])
            obs, _, _, _, _ = env.step(actions)
        if args_cli.real_time:
            sleep = dt - (time.time() - start)
            if sleep > 0:
                time.sleep(sleep)
        if (step + 1) % 100 == 0:
            print(f"[HiSAF][record] step {step + 1}/{total_steps}", flush=True)
    print(f"[HiSAF][record] rollout done in {time.time() - t0:.1f}s; closing env (flushes the clip)")
    env.close()

    # 5. report
    clips = sorted(f for f in os.listdir(output_dir) if f.endswith(".mp4")) if os.path.isdir(output_dir) else []
    meta = {
        "checkpoint": checkpoint,
        "task": task,
        "scenario": scenario,
        "model_type": os.environ.get("HISAF_MODEL_TYPE"),
        "seed": int(args_cli.seed),
        "num_envs": int(args_cli.num_envs),
        "video_length": int(args_cli.video_length),
        "step_offset": int(args_cli.step_offset),
        "fps": args_cli.fps,
        "overrides": overrides,
        "clips": [os.path.join(output_dir, c) for c in clips],
        "stamp": stamp,
    }
    with open(os.path.join(output_dir, "record_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if clips:
        for c in clips:
            print(f"[HiSAF][record] VIDEO: {os.path.join(output_dir, c)}")
        return 0
    print(f"[HiSAF][record][ERROR] no mp4 written under {output_dir}")
    return 1


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
