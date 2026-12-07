# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""
HiSAF checkpoint evaluation script for skrl policies.

This script is intentionally separate from train.py/play.py:
  - train.py updates parameters.
  - play.py is primarily interactive/visual validation.
  - eval.py loads a checkpoint, runs inference only, and writes a machine-readable
    evaluation JSON for one scenario.

Typical usage is through project-root eval.sh, which runs eval.py over multiple
scenarios and aggregates a report.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from hisaf.compat import strip_legacy_launcher_flags  # Isaac Lab 3.0: drop 2.x --headless/--enable_cameras flags

sys.argv, _legacy_flags = strip_legacy_launcher_flags(sys.argv)

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Evaluate a HiSAF skrl checkpoint without training.")
parser.add_argument("--num_envs", type=int, default=512, help="Number of parallel envs.")
parser.add_argument("--task", type=str, default="Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0", help="Task name.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint.")
parser.add_argument("--steps", type=int, default=100, help="Number of env steps to evaluate.")
parser.add_argument("--action_hold", type=int, default=1, help="Repeat the last policy action for N env steps during evaluation. 1 disables action hold.")
parser.add_argument("--seed", type=int, default=None, help="Environment seed.")
parser.add_argument("--output_json", type=str, required=True, help="Where to write evaluation JSON.")
parser.add_argument("--warmup_steps", type=int, default=30, help="Number of initial policy queries to discard as warmup (JIT/CUDA warmup, not representative of steady-state latency).")
parser.add_argument("--speed_report_json", type=str, default=None, help="Optional separate path to write the inference-speed report JSON.")
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="ML framework used by skrl.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="RL algorithm.",
)
parser.add_argument(
    "--agent",
    type=str,
    default=None,
    help="Agent config entry point. Defaults to skrl_cfg_entry_point for PPO.",
)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# Clear argv for Hydra overrides such as env.force_scenario=3.
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym
import skrl
import torch
from packaging import version

if args_cli.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
else:
    from skrl.utils.runner.jax import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import isaaclab_tasks  # noqa: F401
import hisaf.tasks  # noqa: F401
from hisaf.learning.models.registry import make_hisaf_model


SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    raise SystemExit(1)


if args_cli.agent is None:
    algorithm = args_cli.algorithm.lower()
    agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"
else:
    agent_cfg_entry_point = args_cli.agent
    algorithm = agent_cfg_entry_point.split("_cfg")[0].split("skrl_")[-1].lower()


def _install_hisaf_registry_runner_patch():
    """Patch skrl Runner so eval loads the same HiSAF registry model as train/play."""
    model_type = os.environ.get("HISAF_MODEL_TYPE") or os.environ.get("MODEL_TYPE")
    explicit_enable = os.environ.get("HISAF_USE_TRANSFORMER_MODEL", "0") == "1"
    explicit_disable = os.environ.get("HISAF_DISABLE_REGISTRY_MODEL_PATCH", "0") == "1"

    if explicit_disable:
        print("[HiSAF][Eval] registry model patch disabled by HISAF_DISABLE_REGISTRY_MODEL_PATCH=1")
        return

    if not model_type and not explicit_enable:
        print("[HiSAF][Eval] registry model patch disabled: no HISAF_MODEL_TYPE/MODEL_TYPE set")
        return

    if model_type:
        os.environ["HISAF_MODEL_TYPE"] = model_type
    else:
        os.environ.setdefault("HISAF_MODEL_TYPE", "temporal_predictive_lstm")

    from skrl.utils.runner.torch.runner import Runner as TorchRunner

    if getattr(TorchRunner._generate_models, "_hisaf_eval_patched", False):
        return

    _orig_generate_models = TorchRunner._generate_models

    def _make_hisaf_model_for_env(env):
        model_type_local = os.environ.get("HISAF_MODEL_TYPE", os.environ.get("MODEL_TYPE", "temporal_predictive_lstm"))
        model = make_hisaf_model(
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=env.device,
            model_type=model_type_local,
        )
        print(f"[HiSAF][Eval] HISAF_MODEL_TYPE={model_type_local}")
        print(f"[HiSAF][Eval] Model class={model.__class__.__name__}")
        return model

    def _patched_generate_models(self, env, cfg):
        models = _orig_generate_models(self, env, cfg)
        print("[HiSAF][Eval] skrl generated model keys:", list(models.keys()) if isinstance(models, dict) else type(models))

        if isinstance(models, dict) and "policy" in models and "value" in models:
            model = _make_hisaf_model_for_env(env)
            models["policy"] = model
            models["value"] = model
            print("[HiSAF][Eval] Using HiSAF registry model for direct policy/value")
            return models

        if isinstance(models, dict) and "agent" in models:
            agent_models = models["agent"]
            if isinstance(agent_models, dict) and "policy" in agent_models and "value" in agent_models:
                model = _make_hisaf_model_for_env(env)
                agent_models["policy"] = model
                agent_models["value"] = model
                print("[HiSAF][Eval] Using HiSAF registry model for nested agent policy/value")
                return models

        raise RuntimeError(f"Unsupported skrl model structure in eval: {type(models)} / {models.keys() if isinstance(models, dict) else ''}")

    _patched_generate_models._hisaf_eval_patched = True
    TorchRunner._generate_models = _patched_generate_models
    print("[HiSAF][Eval] Installed HiSAF registry Runner model patch")


def _tensor_sum(x: Any) -> float:
    if x is None:
        return 0.0
    if isinstance(x, dict):
        return float(sum(_tensor_sum(v) for v in x.values()))
    if torch.is_tensor(x):
        return float(x.detach().float().sum().cpu().item())
    try:
        return float(x)
    except Exception:
        return 0.0


def _tensor_numel(x: Any) -> int:
    if x is None:
        return 0
    if isinstance(x, dict):
        return int(sum(_tensor_numel(v) for v in x.values()))
    if torch.is_tensor(x):
        return int(x.numel())
    return 1



def _tensor_bool_flat(x: Any) -> torch.Tensor:
    """Return a flattened bool tensor for terminated/truncated masks."""
    if x is None:
        return torch.zeros(0, dtype=torch.bool)
    if isinstance(x, dict):
        parts = [_tensor_bool_flat(v) for v in x.values()]
        parts = [v for v in parts if v.numel() > 0]
        if not parts:
            return torch.zeros(0, dtype=torch.bool)
        return torch.cat(parts, dim=0)
    if torch.is_tensor(x):
        return x.detach().bool().reshape(-1)
    try:
        return torch.as_tensor(x).bool().reshape(-1)
    except Exception:
        return torch.zeros(0, dtype=torch.bool)


def _raw_bool_attr_flat(obj: Any, name: str, reference: torch.Tensor) -> torch.Tensor:
    """Read raw_env boolean mask and align it with the done mask."""
    val = getattr(obj, name, None)
    if val is None:
        return torch.zeros_like(reference, dtype=torch.bool)

    if torch.is_tensor(val):
        out = val.detach().bool().reshape(-1)
    else:
        try:
            out = torch.as_tensor(val).bool().reshape(-1)
        except Exception:
            return torch.zeros_like(reference, dtype=torch.bool)

    out = out.to(device=reference.device)
    if out.numel() == reference.numel():
        return out

    if out.numel() > reference.numel():
        return out[: reference.numel()]

    padded = torch.zeros_like(reference, dtype=torch.bool)
    padded[: out.numel()] = out
    return padded

def _raw_float_attr_flat(obj: Any, name: str, reference: torch.Tensor, default: float = 0.0) -> torch.Tensor:
    """Read raw_env float vector and align it with the done mask."""
    val = getattr(obj, name, None)
    if val is None:
        return torch.full_like(reference, float(default), dtype=torch.float32)

    if torch.is_tensor(val):
        out = val.detach().float().reshape(-1)
    else:
        try:
            out = torch.as_tensor(val).float().reshape(-1)
        except Exception:
            return torch.full_like(reference, float(default), dtype=torch.float32)

    out = out.to(device=reference.device)
    if out.numel() == reference.numel():
        return out

    if out.numel() > reference.numel():
        return out[: reference.numel()]

    padded = torch.full_like(reference, float(default), dtype=torch.float32)
    padded[: out.numel()] = out
    return padded


def _clone_actions_for_hold(actions: Any) -> Any:
    """Clone cached policy actions before reusing them for action-hold eval."""
    if isinstance(actions, dict):
        return {k: _clone_actions_for_hold(v) for k, v in actions.items()}
    if torch.is_tensor(actions):
        return actions.detach().clone()
    return actions


def _safe_float_attr(obj: Any, name: str, default: float = 0.0) -> float:
    val = getattr(obj, name, default)
    if torch.is_tensor(val):
        return float(val.detach().float().sum().cpu().item())
    try:
        return float(val)
    except Exception:
        return float(default)


def _read_force_scenario_from_hydra_args() -> str:
    for item in hydra_args:
        if item.startswith("env.force_scenario="):
            return item.split("=", 1)[1]
    return os.environ.get("HISAF_EVAL_SCENARIO", "<unset>")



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
    checkpoint = Path(args_cli.checkpoint).expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    experiment_cfg["seed"] = args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
    env_cfg.seed = experiment_cfg["seed"]

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    _apply_hisaf_temporal_env_overrides(env_cfg)

    log_dir = checkpoint.parent.parent
    env_cfg.log_dir = str(log_dir)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    raw_env = env.unwrapped

    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)

    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

    _install_hisaf_registry_runner_patch()
    runner = Runner(env, experiment_cfg)

    print(f"[HiSAF][Eval] Loading checkpoint: {checkpoint}")
    runner.agent.load(str(checkpoint))
    runner.agent.set_running_mode("eval")

    obs, _ = env.reset()

    action_hold = max(1, int(args_cli.action_hold))
    cached_actions: Any | None = None
    policy_query_count = 0

    reward_sum = 0.0
    reward_numel = 0
    terminated_sum = 0.0
    truncated_sum = 0.0

    # Direct eval counters. Do not rely on raw_env.hisaf_* counters here because
    # training metrics code may reset them at rollout boundaries.
    eval_done_count = 0.0
    eval_success_count = 0.0
    eval_goal_reach_success_count = 0.0
    eval_collision_count = 0.0
    eval_out_of_road_count = 0.0
    eval_termination_out_of_road_count = 0.0
    eval_fall_count = 0.0
    eval_timeout_count = 0.0
    eval_success_out_of_road_count = 0.0
    eval_road_offset_ratio_done_sum = 0.0
    eval_road_offset_done_count = 0.0
    eval_road_offset_gt_5pct_count = 0.0
    eval_road_offset_gt_10pct_count = 0.0
    eval_road_offset_gt_15pct_count = 0.0

    start_time = time.time()

    inference_latencies_s: list[float] = []

    for step in range(int(args_cli.steps)):
        with torch.inference_mode():
            if cached_actions is None or (step % action_hold) == 0:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _query_start = time.perf_counter()

                outputs = runner.agent.act(obs, timestep=0, timesteps=0)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _query_elapsed = time.perf_counter() - _query_start
                inference_latencies_s.append(_query_elapsed)
                if hasattr(env, "possible_agents"):
                    actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in env.possible_agents}
                else:
                    actions = outputs[-1].get("mean_actions", outputs[0])
                cached_actions = _clone_actions_for_hold(actions)
                policy_query_count += 1
            else:
                actions = _clone_actions_for_hold(cached_actions)

            obs, rewards, terminated, truncated, infos = env.step(actions)

        reward_sum += _tensor_sum(rewards)
        reward_numel += _tensor_numel(rewards)
        terminated_sum += _tensor_sum(terminated)
        truncated_sum += _tensor_sum(truncated)

        terminated_mask = _tensor_bool_flat(terminated)
        truncated_mask = _tensor_bool_flat(truncated)

        if terminated_mask.numel() == 0 and truncated_mask.numel() == 0:
            done_mask = torch.zeros(0, dtype=torch.bool)
        elif terminated_mask.numel() == 0:
            done_mask = truncated_mask
        elif truncated_mask.numel() == 0:
            done_mask = terminated_mask
        else:
            done_mask = terminated_mask | truncated_mask

        if done_mask.numel() > 0:
            done_mask = done_mask.bool()
            reached_goal = _raw_bool_attr_flat(raw_env, "_last_reached_goal", done_mask)
            collision = _raw_bool_attr_flat(raw_env, "_last_collision", done_mask)
            out_of_road = _raw_bool_attr_flat(raw_env, "_last_out_of_road", done_mask)
            if hasattr(raw_env, "_last_termination_out_of_road"):
                termination_out_of_road = _raw_bool_attr_flat(raw_env, "_last_termination_out_of_road", done_mask)
            else:
                termination_out_of_road = out_of_road
            if hasattr(raw_env, "_last_success_out_of_road"):
                success_out_of_road = _raw_bool_attr_flat(raw_env, "_last_success_out_of_road", done_mask)
            else:
                success_out_of_road = out_of_road
            fall_down = _raw_bool_attr_flat(raw_env, "_last_fall_down", done_mask)
            time_out = _raw_bool_attr_flat(raw_env, "_last_time_out", done_mask)

            goal_reach_success = reached_goal & (~collision) & (~fall_down)
            success = reached_goal & (~collision) & (~success_out_of_road) & (~fall_down)
            road_offset_ratio = _raw_float_attr_flat(raw_env, "_last_road_offset_ratio", done_mask, default=0.0)

            eval_done_count += float(done_mask.float().sum().cpu().item())
            eval_success_count += float((success & done_mask).float().sum().cpu().item())
            eval_goal_reach_success_count += float((goal_reach_success & done_mask).float().sum().cpu().item())
            eval_collision_count += float((collision & done_mask).float().sum().cpu().item())
            eval_out_of_road_count += float((out_of_road & done_mask).float().sum().cpu().item())
            eval_termination_out_of_road_count += float((termination_out_of_road & done_mask).float().sum().cpu().item())
            eval_success_out_of_road_count += float((success_out_of_road & done_mask).float().sum().cpu().item())
            eval_fall_count += float((fall_down & done_mask).float().sum().cpu().item())
            eval_timeout_count += float((time_out & done_mask).float().sum().cpu().item())
            done_float_eval = done_mask.float()
            eval_road_offset_ratio_done_sum += float((road_offset_ratio * done_float_eval).sum().cpu().item())
            eval_road_offset_done_count += float(done_float_eval.sum().cpu().item())
            eval_road_offset_gt_5pct_count += float(((road_offset_ratio >= 0.05) & done_mask).float().sum().cpu().item())
            eval_road_offset_gt_10pct_count += float(((road_offset_ratio >= 0.10) & done_mask).float().sum().cpu().item())
            eval_road_offset_gt_15pct_count += float(((road_offset_ratio >= 0.15) & done_mask).float().sum().cpu().item())

        if (step + 1) % max(1, int(args_cli.steps) // 5) == 0:
            print(f"[HiSAF][Eval] step {step + 1}/{args_cli.steps}")

    elapsed_s = time.time() - start_time

    done_count = eval_done_count
    success_count = eval_success_count
    goal_reach_success_count = eval_goal_reach_success_count
    collision_count = eval_collision_count
    out_of_road_count = eval_out_of_road_count
    termination_out_of_road_count = eval_termination_out_of_road_count
    fall_count = eval_fall_count
    timeout_count = eval_timeout_count
    success_out_of_road_count = eval_success_out_of_road_count

    denom_done = max(done_count, 1.0)
    road_offset_denom = max(eval_road_offset_done_count, 1.0)
    denom_rewards = max(reward_numel, 1)

    result = {
        "task": args_cli.task,
        "model_type": os.environ.get("HISAF_MODEL_TYPE", os.environ.get("MODEL_TYPE", "<unset>")),
        "checkpoint": str(checkpoint),
        "scenario": _read_force_scenario_from_hydra_args(),
        "num_envs": int(args_cli.num_envs),
        "steps": int(args_cli.steps),
        "action_hold": action_hold,
        "policy_query_count": policy_query_count,
        "seed": args_cli.seed,
        "elapsed_s": elapsed_s,
        "reward_sum": reward_sum,
        "reward_mean": reward_sum / denom_rewards,
        "reward_numel": reward_numel,
        "terminated_count": terminated_sum,
        "truncated_count": truncated_sum,
        "done_count": done_count,
        "success_count": success_count,
        "goal_reach_success_count": goal_reach_success_count,
        "collision_count": collision_count,
        "out_of_road_count": out_of_road_count,
        "termination_out_of_road_count": termination_out_of_road_count,
        "success_out_of_road_count": success_out_of_road_count,
        "success_road_tolerance_m": float(getattr(raw_env.cfg, "success_road_tolerance_m", 0.0)),
        "success_multi_dynamic_road_tolerance_m": float(
            getattr(raw_env.cfg, "success_multi_dynamic_road_tolerance_m", 0.0)
        ),
        "success_ignore_out_of_road": bool(getattr(raw_env.cfg, "success_ignore_out_of_road", False)),
        "hard_road_tolerance_m": float(getattr(raw_env.cfg, "hard_road_tolerance_m", 0.0)),
        "multi_dynamic_hard_road_tolerance_m": float(getattr(raw_env.cfg, "multi_dynamic_hard_road_tolerance_m", 0.0)),
        "multi_dynamic_ignore_out_of_road_termination": bool(getattr(raw_env.cfg, "multi_dynamic_ignore_out_of_road_termination", False)),
        "multi_dynamic_ignore_out_of_road_reward": bool(getattr(raw_env.cfg, "multi_dynamic_ignore_out_of_road_reward", False)),
        "fall_count": fall_count,
        "timeout_count": timeout_count,
        "success_rate_per_done": success_count / denom_done,
        "goal_reach_success_rate_per_done": goal_reach_success_count / denom_done,
        "road_offset_ratio_done_mean": eval_road_offset_ratio_done_sum / road_offset_denom,
        "road_offset_gt_5pct_count": eval_road_offset_gt_5pct_count,
        "road_offset_gt_5pct_rate_per_done": eval_road_offset_gt_5pct_count / denom_done,
        "road_offset_gt_10pct_count": eval_road_offset_gt_10pct_count,
        "road_offset_gt_10pct_rate_per_done": eval_road_offset_gt_10pct_count / denom_done,
        "road_offset_gt_15pct_count": eval_road_offset_gt_15pct_count,
        "road_offset_gt_15pct_rate_per_done": eval_road_offset_gt_15pct_count / denom_done,
        "collision_rate_per_done": collision_count / denom_done,
        "out_of_road_rate_per_done": out_of_road_count / denom_done,
        "termination_out_of_road_rate_per_done": termination_out_of_road_count / denom_done,
        "success_out_of_road_rate_per_done": success_out_of_road_count / denom_done,
        "fall_rate_per_done": fall_count / denom_done,
        "timeout_rate_per_done": timeout_count / denom_done,
        "cmd_vx_mean": _safe_float_attr(raw_env, "hisaf_cmd_vx_mean", 0.0),
        "cmd_vy_mean": _safe_float_attr(raw_env, "hisaf_cmd_vy_mean", 0.0),
        "heading_error_abs_mean": _safe_float_attr(raw_env, "hisaf_heading_error_abs_mean", 0.0),
        "near_danger_rate": _safe_float_attr(raw_env, "hisaf_near_danger_rate", 0.0),
        "danger_zone_rate": _safe_float_attr(raw_env, "hisaf_danger_zone_rate", 0.0),
        "interaction_zone_rate": _safe_float_attr(raw_env, "hisaf_interaction_zone_rate", 0.0),
    }

    warmup = max(0, int(args_cli.warmup_steps))
    steady_latencies = inference_latencies_s[warmup:] if len(inference_latencies_s) > warmup else inference_latencies_s

    def _pct(sorted_vals, p):
        if not sorted_vals:
            return float("nan")
        idx = min(len(sorted_vals) - 1, max(0, int(round(p / 100.0 * (len(sorted_vals) - 1)))))
        return sorted_vals[idx]

    sorted_lat = sorted(steady_latencies)
    n_samples = len(sorted_lat)
    speed_report = {
        "num_envs": int(args_cli.num_envs),
        "total_policy_queries": len(inference_latencies_s),
        "warmup_queries_discarded": min(warmup, len(inference_latencies_s)),
        "steady_state_samples": n_samples,
        "latency_ms_mean": (sum(sorted_lat) / n_samples * 1000.0) if n_samples else float("nan"),
        "latency_ms_p50": _pct(sorted_lat, 50) * 1000.0,
        "latency_ms_p95": _pct(sorted_lat, 95) * 1000.0,
        "latency_ms_p99": _pct(sorted_lat, 99) * 1000.0,
        "latency_ms_max": (max(sorted_lat) * 1000.0) if n_samples else float("nan"),
        "hz_mean": (n_samples / sum(sorted_lat)) if n_samples and sum(sorted_lat) > 0 else float("nan"),
        "hz_p95_latency_based": (1.0 / _pct(sorted_lat, 95)) if n_samples and _pct(sorted_lat, 95) > 0 else float("nan"),
    }
    result["inference_speed"] = speed_report

    print("============================================================")
    print("[HiSAF][InferenceSpeed] Steady-state single-query policy inference latency")
    print(f"[HiSAF][InferenceSpeed] num_envs={speed_report['num_envs']} samples={n_samples} (discarded {speed_report['warmup_queries_discarded']} warmup queries)")
    print(f"[HiSAF][InferenceSpeed] mean={speed_report['latency_ms_mean']:.3f} ms  ({speed_report['hz_mean']:.2f} Hz)")
    print(f"[HiSAF][InferenceSpeed] p50={speed_report['latency_ms_p50']:.3f} ms  p95={speed_report['latency_ms_p95']:.3f} ms  p99={speed_report['latency_ms_p99']:.3f} ms  max={speed_report['latency_ms_max']:.3f} ms")
    print(f"[HiSAF][InferenceSpeed] conservative Hz (based on p95 latency)={speed_report['hz_p95_latency_based']:.2f} Hz")
    print("============================================================")

    out_path = Path(args_cli.output_json).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True))

    if args_cli.speed_report_json:
        speed_path = Path(args_cli.speed_report_json).expanduser().resolve()
        speed_path.parent.mkdir(parents=True, exist_ok=True)
        speed_path.write_text(json.dumps(speed_report, indent=2, sort_keys=True))
        print(f"[HiSAF][InferenceSpeed] Wrote: {speed_path}")

    print("[HiSAF][Eval] Result:")
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"[HiSAF][Eval] Wrote: {out_path}")

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
