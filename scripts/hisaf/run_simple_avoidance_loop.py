from __future__ import annotations

import argparse
import math

import torch

import sys

from hisaf.compat import strip_legacy_launcher_flags  # Isaac Lab 3.0: drop 2.x --headless/--enable_cameras flags

sys.argv, _legacy_flags = strip_legacy_launcher_flags(sys.argv)

from isaaclab.app import AppLauncher


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="Isaac-HiSAF-Go2-Avoidance-Direct-v0")
    parser.add_argument("--num_steps", type=int, default=2000)
    parser.add_argument("--debug_interval", type=int, default=0)
    parser.add_argument("--scenario", type=int, default=-1, help="-1 random, 0 baseline, 1 static_center, 2 static_offset, 3 dynamic_crossing")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


class SimpleSensorAvoidancePolicy:
    """Tiny hand-written split-action policy.

    Output:
        logits [num_envs, 16]

    Layout:
        direction logits [0:9]
        yaw logits       [9:16]
    """

    def __init__(self, device):
        self.device = device

    @torch.no_grad()
    def __call__(self, env):
        uenv = env.unwrapped
        root_pos = uenv.robot.data.root_pos_w.torch

        rel = uenv.obstacle_pos_w[:, :2] - root_pos[:, :2]
        dist = torch.norm(rel, dim=-1)

        logits = torch.zeros((uenv.num_envs, 16), device=self.device)

        # Default: forward + neutral yaw
        logits[:, 0] = 3.0
        logits[:, 9 + 3] = 3.0

        obs_y = rel[:, 1]
        near = dist < 1.5
        very_near = dist < 0.75

        # Obstacle on left -> forward right + yaw right
        left_blocked = near & (obs_y > 0.0)
        logits[left_blocked] = 0.0
        logits[left_blocked, 6] = 4.0
        logits[left_blocked, 9 + 2] = 3.5

        # Obstacle on right -> forward left + yaw left
        right_blocked = near & (obs_y <= 0.0)
        logits[right_blocked] = 0.0
        logits[right_blocked, 4] = 4.0
        logits[right_blocked, 9 + 4] = 3.5

        # Very close -> backward/stop + neutral yaw
        logits[very_near] = 0.0
        logits[very_near, 1] = 3.5
        logits[very_near, 8] = 2.5
        logits[very_near, 9 + 3] = 3.0

        return logits


def main():
    args = parse_args()

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import hisaf.tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    env = gym.make(args.task, cfg=env_cfg)

    # Force scenario if the cfg supports it.
    if hasattr(env.unwrapped.cfg, "force_scenario"):
        env.unwrapped.cfg.force_scenario = int(args.scenario)

    obs, info = env.reset()

    device = env.unwrapped.device
    policy = SimpleSensorAvoidancePolicy(device)

    print("[HiSAF LOOP] task:", args.task)
    print("[HiSAF LOOP] num_envs:", env.unwrapped.num_envs)
    print("[HiSAF LOOP] device:", device)
    print("[HiSAF LOOP] scenario:", args.scenario)
    print("[HiSAF LOOP] observation keys:", obs.keys() if isinstance(obs, dict) else type(obs))

    for step in range(args.num_steps):
        action = policy(env)
        obs, reward, terminated, truncated, info = env.step(action)

        if args.debug_interval > 0 and step % args.debug_interval == 0:
            uenv = env.unwrapped
            env_id = 0
            root_pos = uenv.robot.data.root_pos_w.torch[env_id].detach().cpu().tolist()
            root_vel = uenv.robot.data.root_lin_vel_w.torch[env_id].detach().cpu().tolist()
            cmd = uenv.locomotion_command_w[env_id].detach().cpu().tolist()
            rel_obs = (uenv.obstacle_pos_w[env_id] - uenv.robot.data.root_pos_w.torch[env_id]).detach().cpu().tolist()
            scenario = int(uenv.scenario_ids[env_id].detach().cpu().item())

            print(
                "[HiSAF LOOP DEBUG]",
                f"step={step}",
                f"scenario={scenario}",
                f"action={action[env_id].detach().cpu().tolist()}",
                f"reward={reward[env_id].detach().cpu().item():.3f}",
                f"root_pos={root_pos}",
                f"root_vel={root_vel}",
                f"locomotion_cmd={cmd}",
                f"obstacle_rel={rel_obs}",
                "sensor_input=GT_PLACEHOLDER",
            )

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
