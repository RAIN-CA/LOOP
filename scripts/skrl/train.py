# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to train RL agent with skrl.

Visit the skrl documentation (https://skrl.readthedocs.io) to see the examples structured in
a more user-friendly way.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from hisaf.compat import strip_legacy_launcher_flags  # torch-only import, safe before Kit starts

# Isaac Lab 3.0: --headless / --enable_cameras are no longer AppLauncher flags (headless is the
# default, `--viz kit` opens the viewport). Strip them so the old shell scripts keep working.
sys.argv, _legacy_flags = strip_legacy_launcher_flags(sys.argv)

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with skrl.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent",
    type=str,
    default=None,
    help=(
        "Name of the RL agent configuration entry point. Defaults to None, in which case the argument "
        "--algorithm is used to determine the default agent configuration entry point."
    ),
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint to resume training.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="The RL algorithm used for training the skrl agent.",
)
parser.add_argument(
    "--ray-proc-id", "-rid", type=int, default=None, help="Automatically configured by Ray integration, otherwise None."
)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video (headless Kit capture needs the offscreen renderer)
if args_cli.video or _legacy_flags["enable_cameras"]:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import logging
import os
import random
import time
from datetime import datetime

import gymnasium as gym
import skrl
from packaging import version

# check for minimum supported skrl version
SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    exit()

if args_cli.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
elif args_cli.ml_framework.startswith("jax"):
    from skrl.utils.runner.jax import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.skrl import SkrlVecEnvWrapper
from hisaf.compat.video import configure_video_recording
from hisaf.learning.models.registry import make_hisaf_model

# Optional debug helper: identify which PPO memory sample is None.
# Enable with: HISAF_SKRL_DEBUG_NONE=1
def _install_skrl_none_debug_patch():
    import os
    if os.environ.get("HISAF_SKRL_DEBUG_NONE", "0") != "1":
        return

    try:
        from skrl.memories.torch.base import Memory
    except Exception as exc:
        print("[HiSAF][WARN] Could not import skrl Memory for debug patch:", exc)
        return

    if getattr(Memory.add_samples, "_hisaf_debug_patched", False):
        return

    _orig_add_samples = Memory.add_samples

    def _debug_add_samples(self, **tensors):
        none_keys = [k for k, v in tensors.items() if v is None]
        if none_keys:
            print("[HiSAF][SKRL NONE DEBUG] Memory.add_samples received None keys:", none_keys)
            for k, v in tensors.items():
                if v is None:
                    print(f"  {k}: None")
                else:
                    try:
                        print(f"  {k}: type={type(v)} shape={tuple(v.shape)} dtype={getattr(v, 'dtype', None)}")
                    except Exception:
                        print(f"  {k}: type={type(v)}")
            raise RuntimeError(f"SKRL Memory.add_samples None keys: {none_keys}")
        return _orig_add_samples(self, **tensors)

    _debug_add_samples._hisaf_debug_patched = True
    Memory.add_samples = _debug_add_samples
    print("[HiSAF] Installed skrl Memory.add_samples None debug patch")


import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

# import logger
logger = logging.getLogger(__name__)

import hisaf.tasks  # noqa: F401

# config shortcuts
if args_cli.agent is None:
    algorithm = args_cli.algorithm.lower()
    agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"
else:
    agent_cfg_entry_point = args_cli.agent
    algorithm = agent_cfg_entry_point.split("_cfg")[0].split("skrl_")[-1].lower()




def _install_hisaf_transformer_runner_patch():
    """Patch skrl Runner to use HiSAF Transformer shared actor-critic.

    IsaacLab/skrl may return models in either of these structures:
        {"policy": model, "value": model}
    or:
        {"agent": {"policy": model, "value": model}}

    This patch supports both.
    """
    import os
    if os.environ.get("HISAF_USE_TRANSFORMER_MODEL", "1") != "1":
        print("[HiSAF] Transformer model patch disabled")
        return

    from skrl.utils.runner.torch.runner import Runner

    if getattr(Runner._generate_models, "_hisaf_transformer_patched", False):
        return

    _orig_generate_models = Runner._generate_models

    def _make_transformer_for_env(env):
        model_type = os.environ.get("HISAF_MODEL_TYPE", "gru")
        model = make_hisaf_model(
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=env.device,
            model_type=model_type,
        )
        print(f"[HiSAF] HISAF_MODEL_TYPE={model_type}")
        print(f"[HiSAF] Model class={model.__class__.__name__}")
        return model

    def _patched_generate_models(self, env, cfg):
        models = _orig_generate_models(self, env, cfg)

        print("[HiSAF] skrl generated model keys:", list(models.keys()))

        # Case A: direct shared role dict
        #   {"policy": ..., "value": ...}
        if isinstance(models, dict) and "policy" in models and "value" in models:
            model = _make_transformer_for_env(env)
            models["policy"] = model
            models["value"] = model
            print("[HiSAF] Using HiSAF registry model for direct policy/value")
            print(model)
            return models

        # Case B: single-agent nested dict
        #   {"agent": {"policy": ..., "value": ...}}
        if isinstance(models, dict) and "agent" in models:
            agent_models = models["agent"]

            if isinstance(agent_models, dict) and "policy" in agent_models and "value" in agent_models:
                model = _make_transformer_for_env(env)
                agent_models["policy"] = model
                agent_models["value"] = model
                print("[HiSAF] Using HiSAF registry model for nested agent policy/value")
                print(model)
                return models

            # Some skrl versions may store a single shared model object under agent.
            # In that case, expose the structure for debugging instead of guessing.
            print("[HiSAF][ERROR] models['agent'] type:", type(agent_models))
            if isinstance(agent_models, dict):
                print("[HiSAF][ERROR] models['agent'] keys:", list(agent_models.keys()))
            raise RuntimeError("Unsupported nested skrl model structure under key 'agent'")

        print("[HiSAF][ERROR] Unsupported skrl model structure:")
        print("  type(models):", type(models))
        if isinstance(models, dict):
            for k, v in models.items():
                print("  key:", k, "type:", type(v))
                if isinstance(v, dict):
                    print("    nested keys:", list(v.keys()))
        raise RuntimeError(f"Unexpected skrl models keys: {list(models.keys()) if isinstance(models, dict) else type(models)}")

    _patched_generate_models._hisaf_transformer_patched = True
    Runner._generate_models = _patched_generate_models
    print("[HiSAF] Installed Transformer Runner model patch")




def _apply_hisaf_temporal_env_overrides(env_cfg):
    """Synchronize temporal observation hyperparameters from env vars.

    This keeps the task observation interface consistent with the model config:
        model.history_len
        task.radar_bev_history_len
        env_cfg.observation_space

    For VelHistory tasks:
        obs = history_len * 16 * 16 + history_len * 3 + 2

    For non-VelHistory tasks:
        obs = history_len * 16 * 16 + 2
    """
    import os

    def _env_int(*names):
        for name in names:
            value = os.environ.get(name, "").strip()
            if value:
                return int(value)
        return None

    history_len = _env_int("HISAF_RADAR_BEV_HISTORY_LEN", "HISAF_MODEL_HISTORY_LEN")
    if history_len is None:
        return

    if history_len <= 0:
        raise ValueError(f"history_len must be positive, got {history_len}")

    if hasattr(env_cfg, "radar_bev_history_len"):
        env_cfg.radar_bev_history_len = history_len
    else:
        print("[HiSAF][WARN] env_cfg has no radar_bev_history_len")

    grid_size = int(getattr(env_cfg, "radar_bev_grid_size", 16))
    goal_dim = 2
    bev_dim = history_len * grid_size * grid_size

    velocity_enabled = bool(getattr(env_cfg, "radar_bev_velocity_history_enabled", False))
    if os.environ.get("HISAF_VELOCITY_HISTORY_ENABLE", "0").strip() == "1":
        velocity_enabled = True
        if hasattr(env_cfg, "radar_bev_velocity_history_enabled"):
            env_cfg.radar_bev_velocity_history_enabled = True

    velocity_dim = _env_int("HISAF_MODEL_VELOCITY_DIM")
    if velocity_dim is None:
        velocity_dim = int(getattr(env_cfg, "radar_bev_velocity_history_dim", 3))

    obs_dim = bev_dim + goal_dim
    if velocity_enabled:
        obs_dim += history_len * velocity_dim

    if hasattr(env_cfg, "observation_space"):
        env_cfg.observation_space = obs_dim
    else:
        print("[HiSAF][WARN] env_cfg has no observation_space")

    os.environ.setdefault("HISAF_MODEL_HISTORY_LEN", str(history_len))
    os.environ["HISAF_RADAR_BEV_HISTORY_LEN"] = str(history_len)

    print(
        "[HiSAF] temporal env override:",
        f"history_len={history_len}",
        f"grid_size={grid_size}",
        f"velocity_enabled={velocity_enabled}",
        f"velocity_dim={velocity_dim}",
        f"observation_space={obs_dim}",
    )

@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    """Train with skrl agent."""
    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # check for invalid combination of CPU device with distributed training
    if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
        raise ValueError(
            "Distributed training is not supported when using CPU device. "
            "Please use GPU device (e.g., --device cuda) for distributed training."
        )

    # multi-gpu training config
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
    # max iterations for training.
    # skrl trainer.timesteps counts vectorized environment steps, while a PPO
    # iteration collects rollouts * num_envs transitions.
    # Therefore:
    #   trainer.timesteps = max_iterations * rollouts * num_envs
    if args_cli.max_iterations:
        # skrl's trainer progress is already vectorized-env aware in this runner path.
        # Use max_iterations * rollouts, not * num_envs, otherwise 1024 env training
        # becomes hundreds of hours.
        agent_cfg["trainer"]["timesteps"] = (
            args_cli.max_iterations * int(agent_cfg["agent"]["rollouts"])
        )
        print(
            "[HiSAF] max_iterations override:",
            args_cli.max_iterations,
            "rollouts:",
            agent_cfg["agent"]["rollouts"],
            "=> trainer.timesteps:",
            agent_cfg["trainer"]["timesteps"],
        )
    # HiSAF iteration-level metrics:
    # skrl PPO performs one policy update after `rollouts` env.step calls.
    # The environment metrics logger uses this value to aggregate env-step
    # rewards into one row per training iteration.
    hisaf_rollouts = int(agent_cfg["agent"].get("rollouts", 1))
    os.environ["HISAF_ITER_ROLLOUTS"] = str(hisaf_rollouts)
    print(f"[HiSAF] HISAF_ITER_ROLLOUTS={hisaf_rollouts}")

    agent_cfg["trainer"]["close_environment_at_exit"] = False
    # configure the ML framework into the global skrl variable
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

    # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    # set the agent and environment seed from command line
    # note: certain randomization occur in the environment initialization so we set the seed here
    agent_cfg["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["seed"]
    env_cfg.seed = agent_cfg["seed"]

    hisaf_reward_profile = os.environ.get("HISAF_REWARD_PROFILE", "").strip() or os.environ.get("REWARD_PROFILE", "").strip()
    if hisaf_reward_profile:
        if hasattr(env_cfg, "reward_profile"):
            env_cfg.reward_profile = hisaf_reward_profile
            print(f"[HiSAF] env.reward_profile={hisaf_reward_profile}")
        else:
            print(f"[HiSAF][WARN] reward profile requested but env_cfg has no reward_profile: {hisaf_reward_profile}")

    def _hisaf_bool_env(name: str) -> bool | None:
        value = os.environ.get(name, "").strip().lower()
        if value == "":
            return None
        return value in ("1", "true", "yes", "on")

    ignore_term = _hisaf_bool_env("HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_TERMINATION")
    if ignore_term is not None:
        if hasattr(env_cfg, "multi_dynamic_ignore_out_of_road_termination"):
            env_cfg.multi_dynamic_ignore_out_of_road_termination = ignore_term
            print(f"[HiSAF] env.multi_dynamic_ignore_out_of_road_termination={ignore_term}")
        else:
            print("[HiSAF][WARN] env_cfg has no multi_dynamic_ignore_out_of_road_termination")

    ignore_reward = _hisaf_bool_env("HISAF_MULTI_DYNAMIC_IGNORE_OUT_OF_ROAD_REWARD")
    if ignore_reward is not None:
        if hasattr(env_cfg, "multi_dynamic_ignore_out_of_road_reward"):
            env_cfg.multi_dynamic_ignore_out_of_road_reward = ignore_reward
            print(f"[HiSAF] env.multi_dynamic_ignore_out_of_road_reward={ignore_reward}")
        else:
            print("[HiSAF][WARN] env_cfg has no multi_dynamic_ignore_out_of_road_reward")

    multi_hard_tol = os.environ.get("MULTI_DYNAMIC_HARD_ROAD_TOLERANCE_M", "").strip()
    if multi_hard_tol:
        if hasattr(env_cfg, "multi_dynamic_hard_road_tolerance_m"):
            env_cfg.multi_dynamic_hard_road_tolerance_m = float(multi_hard_tol)
            print(f"[HiSAF] env.multi_dynamic_hard_road_tolerance_m={multi_hard_tol}")
        else:
            print("[HiSAF][WARN] env_cfg has no multi_dynamic_hard_road_tolerance_m")

    multi_success_tol = os.environ.get("SUCCESS_MULTI_DYNAMIC_ROAD_TOLERANCE_M", "").strip()
    if multi_success_tol:
        if hasattr(env_cfg, "success_multi_dynamic_road_tolerance_m"):
            env_cfg.success_multi_dynamic_road_tolerance_m = float(multi_success_tol)
            print(f"[HiSAF] env.success_multi_dynamic_road_tolerance_m={multi_success_tol}")
        else:
            print("[HiSAF][WARN] env_cfg has no success_multi_dynamic_road_tolerance_m")

    _apply_hisaf_temporal_env_overrides(env_cfg)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{algorithm}_{args_cli.ml_framework}"
    # The Ray Tune workflow extracts experiment name using the logging line below, hence,
    # do not change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg["agent"]["experiment"]["experiment_name"]:
        log_dir += f"_{agent_cfg['agent']['experiment']['experiment_name']}"

    hisaf_experiment_suffix = os.environ.get("HISAF_EXPERIMENT_SUFFIX", "").strip()
    if hisaf_experiment_suffix:
        safe_suffix = "".join(
            c if (c.isalnum() or c in "-_") else "_"
            for c in hisaf_experiment_suffix
        )
        log_dir += f"_{safe_suffix}"
        print(f"[HiSAF] HISAF_EXPERIMENT_SUFFIX={safe_suffix}")

    # set directory into agent config
    agent_cfg["agent"]["experiment"]["directory"] = log_root_path
    agent_cfg["agent"]["experiment"]["experiment_name"] = log_dir
    # update log_dir
    log_dir = os.path.join(log_root_path, log_dir)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # get checkpoint path (to resume training)
    resume_path = retrieve_file_path(args_cli.checkpoint) if args_cli.checkpoint else None

    # set the IO descriptors export flag if requested
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        logger.warning(
            "IO descriptors are only supported for manager based RL environments. No IO descriptors will be exported."
        )

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # Isaac Lab 3.0: video recording is configured on the env cfg (VideoRecorderCfg + Kit
    # visualizer) instead of gym.wrappers.RecordVideo / render_mode="rgb_array".
    if args_cli.video:
        configure_video_recording(
            env_cfg,
            args_cli,
            output_dir=os.path.join(log_dir, "videos", "train"),
            video_length=int(args_cli.video_length),
            prefix="train",
        )
        env_cfg.video_recorders[0].video_interval = int(args_cli.video_interval)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    start_time = time.time()

    # wrap around environment for skrl
    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)  # same as: `wrap_env(env, wrapper="auto")`

    # configure and instantiate the skrl runner
    # https://skrl.readthedocs.io/en/latest/api/utils/runner.html
    _install_hisaf_transformer_runner_patch()
    runner = Runner(env, agent_cfg)

    # load checkpoint (if specified)
    if resume_path:
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.agent.load(resume_path)

    # run training
    _install_skrl_none_debug_patch()
    runner.run()

    print(f"Training time: {round(time.time() - start_time, 2)} seconds")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
