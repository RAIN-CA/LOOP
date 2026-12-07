# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to play a checkpoint of an RL agent from skrl.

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
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from skrl.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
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
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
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
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")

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

import os
import random
import time

import gymnasium as gym
import skrl
import torch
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
from isaaclab.utils.dict import print_dict

from isaaclab_rl.skrl import SkrlVecEnvWrapper
from hisaf.compat.video import configure_video_recording, recorder_total_steps
from hisaf.learning.models.registry import make_hisaf_model
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import hisaf.tasks  # noqa: F401

# config shortcuts
if args_cli.agent is None:
    algorithm = args_cli.algorithm.lower()
    agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"
else:
    agent_cfg_entry_point = args_cli.agent
    algorithm = agent_cfg_entry_point.split("_cfg")[0].split("skrl_")[-1].lower()




def _install_hisaf_transformer_runner_patch():
    """Patch skrl Runner to use the HiSAF registry shared actor-critic in play.

    Training replaces skrl's default MLP SharedModel with a HiSAF registry model
    such as:

        temporal_predictive_transformer
        temporal_predictive_lstm

    Play must construct the same model class before loading the checkpoint;
    otherwise state_dict keys mismatch against the default MLP SharedModel.

    Backward compatibility:
        HISAF_USE_TRANSFORMER_MODEL=1 is no longer required. If HISAF_MODEL_TYPE
        or MODEL_TYPE is set, the registry patch is enabled automatically.
    """
    import os

    model_type = os.environ.get("HISAF_MODEL_TYPE") or os.environ.get("MODEL_TYPE")
    explicit_enable = os.environ.get("HISAF_USE_TRANSFORMER_MODEL", "0") == "1"
    explicit_disable = os.environ.get("HISAF_DISABLE_REGISTRY_MODEL_PATCH", "0") == "1"

    if explicit_disable:
        print("[HiSAF] HiSAF registry model patch disabled by HISAF_DISABLE_REGISTRY_MODEL_PATCH=1")
        return

    if not model_type and not explicit_enable:
        print("[HiSAF] HiSAF registry model patch disabled for play: HISAF_MODEL_TYPE/MODEL_TYPE not set")
        return

    if model_type:
        os.environ["HISAF_MODEL_TYPE"] = model_type
    else:
        os.environ.setdefault("HISAF_MODEL_TYPE", "temporal_predictive_transformer")

    from skrl.utils.runner.torch.runner import Runner

    if getattr(Runner._generate_models, "_hisaf_transformer_patched", False):
        return

    _orig_generate_models = Runner._generate_models

    def _make_transformer_for_env(env):
        model_type = os.environ.get("HISAF_MODEL_TYPE", os.environ.get("MODEL_TYPE", "temporal_predictive_lstm"))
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

        print("[HiSAF] skrl generated model keys:", list(models.keys()) if isinstance(models, dict) else type(models))

        # Case A:
        #   {"policy": model, "value": model}
        if isinstance(models, dict) and "policy" in models and "value" in models:
            model = _make_transformer_for_env(env)
            models["policy"] = model
            models["value"] = model
            print("[HiSAF] Using HiSAF registry model for direct policy/value in play")
            print(model)
            return models

        # Case B observed in your train path:
        #   {"agent": {"policy": model, "value": model}}
        if isinstance(models, dict) and "agent" in models:
            agent_models = models["agent"]

            if isinstance(agent_models, dict) and "policy" in agent_models and "value" in agent_models:
                model = _make_transformer_for_env(env)
                agent_models["policy"] = model
                agent_models["value"] = model
                print("[HiSAF] Using HiSAF registry model for nested agent policy/value in play")
                print(model)
                return models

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
        raise RuntimeError("Unexpected skrl model structure in play")

    _patched_generate_models._hisaf_transformer_patched = True
    Runner._generate_models = _patched_generate_models
    print("[HiSAF] Installed HiSAF registry Runner model patch for play")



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
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, experiment_cfg: dict):
    """Play with skrl agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # configure the ML framework into the global skrl variable
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

        # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    # set the agent and environment seed from command line
    # note: certain randomization occur in the environment initialization so we set the seed here
    experiment_cfg["seed"] = args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
    env_cfg.seed = experiment_cfg["seed"]

    _apply_hisaf_temporal_env_overrides(env_cfg)

    # specify directory for logging experiments (load checkpoint)
    log_root_path = os.path.join("logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    # get checkpoint path
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("skrl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = os.path.abspath(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path, run_dir=f".*_{algorithm}_{args_cli.ml_framework}", other_dirs=["checkpoints"]
        )
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # Isaac Lab 3.0: video recording is configured on the env cfg (VideoRecorderCfg + Kit
    # visualizer) instead of gym.wrappers.RecordVideo / render_mode="rgb_array".
    video_stop_step = None
    if args_cli.video:
        configure_video_recording(
            env_cfg,
            args_cli,
            output_dir=os.path.join(log_dir, "videos", "play"),
            video_length=int(args_cli.video_length),
            prefix="play",
        )
        video_stop_step = recorder_total_steps(env_cfg)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    # get environment (step) dt for real-time evaluation
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    # wrap around environment for skrl
    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)  # same as: `wrap_env(env, wrapper="auto")`

    # configure and instantiate the skrl runner
    # https://skrl.readthedocs.io/en/latest/api/utils/runner.html
    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0  # don't log to TensorBoard
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0  # don't generate checkpoints
    _install_hisaf_transformer_runner_patch()
    runner = Runner(env, experiment_cfg)

    skip_checkpoint_load = os.environ.get("HISAF_SKIP_CHECKPOINT_LOAD", "0") == "1"
    if skip_checkpoint_load:
        print(f"[HiSAF][WARN] HISAF_SKIP_CHECKPOINT_LOAD=1; skip loading model checkpoint: {resume_path}")
        print("[HiSAF][WARN] Agent weights are random. Intended only for policy-to-loco velocity probe.")
    else:
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.agent.load(resume_path)
    # set agent to evaluation mode
    runner.agent.set_running_mode("eval")

    # reset environment
    obs, _ = env.reset()
    timestep = 0
    max_steps = int(os.environ.get("HISAF_PLAY_MAX_STEPS", "0"))
    if max_steps > 0:
        print(f"[HiSAF] HISAF_PLAY_MAX_STEPS={max_steps}")

    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()

        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            outputs = runner.agent.act(obs, timestep=0, timesteps=0)
            # - multi-agent (deterministic) actions
            if hasattr(env, "possible_agents"):
                actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in env.possible_agents}
            # - single-agent (deterministic) actions
            else:
                actions = outputs[-1].get("mean_actions", outputs[0])
            # env stepping
            obs, _, _, _, _ = env.step(actions)
        timestep += 1
        if max_steps > 0 and timestep >= max_steps:
            print(f"[HiSAF] Reached HISAF_PLAY_MAX_STEPS={max_steps}; exiting play loop")
            break

        if args_cli.video:
            # exit the play loop once the recorder has flushed its clip
            if video_stop_step is not None and timestep >= video_stop_step + 1:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
