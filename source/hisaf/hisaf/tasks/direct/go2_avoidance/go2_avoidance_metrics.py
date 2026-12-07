from __future__ import annotations

import csv
import os
from pathlib import Path

import torch


_METRIC_FIELDS = [
    "iteration",
    "env_step_start",
    "env_step_end",
    "rollout_steps",
    "episode_step_mean",
    "scenario_mean",
    "reward_mean",
    "reward_min",
    "reward_max",
    "reward_p50",
    "reward_p90",
    "reward_p99",
    "reward_nonfinite_count",
    "reward_extreme_count",
    "done_count",
    "success_rate",
    "collision_done_rate",
    "out_of_road_done_rate",
    "fall_done_rate",
    "timeout_done_rate",
    "mean_goal_dist_on_done",
    "episode_length_on_done_mean",
    "scenario_static_danger_start_rate",
    "scenario_clear_straight_strict_rate",
    "scenario_dynamic_algo_risk_rate",
    "cold_start_fill_count",
    "radar_history_pending_rate",
    "goal_dist_mean",
    "obstacle_dist_mean",
    "obstacle_dist_min",
    "dynamic_active_rate",
    "path_relevant_rate",
    "observe_but_not_interact_rate",
    "interaction_zone_rate",
    "front_state_rate",
    "rear_state_rate",
    "uncertain_state_rate",
    "danger_zone_rate",
    "near_danger_rate",
    "target_side_progress_mean",
    "wrong_side_progress_mean",
    "target_side_action_rate",
    "wrong_side_action_rate",
    "far_lateral_action_rate",
    "far_lateral_motion_mean",
    "cmd_vx_mean",
    "cmd_vy_mean",
    "cmd_wz_mean",
    "cmd_wz_abs_mean",
    "heading_error_abs_mean",
    "command_update_rate",
    "selected_forward_rate",
    "selected_left_rate",
    "selected_right_rate",
    "selected_stop_rate",
]


def _scalar(x):
    if isinstance(x, torch.Tensor):
        return float(x.detach().mean().cpu().item())
    return float(x)


def _rollout_steps() -> int:
    # One PPO training iteration = rollouts env.step calls.
    # train.py sets this from agent_cfg["agent"]["rollouts"].
    return max(int(os.environ.get("HISAF_ITER_ROLLOUTS", "32")), 1)


def init_hisaf_metrics(env) -> None:
    env.hisaf_env_step = 0
    env.hisaf_iter_index = 0
    env.hisaf_iter_rollout_steps = _rollout_steps()
    env.hisaf_metrics_csv_path = None
    env.hisaf_reward_env_csv_path = None
    env.hisaf_iter_metric_accum = None
    env.hisaf_iter_reward_env_accum = None
    env.hisaf_iter_accum_count = 0

    if os.environ.get("HISAF_METRICS_ENABLE", "0") != "1":
        return
    if os.environ.get("HISAF_METRICS_CSV", "1") != "1":
        return

    log_dir = getattr(env.cfg, "log_dir", None)
    if not log_dir:
        log_dir = os.environ.get("HISAF_METRICS_DIR", "tmp/hisaf_metrics")

    metrics_dir = Path(log_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    env.hisaf_metrics_csv_path = metrics_dir / "hisaf_train_metrics.csv"

    if os.environ.get("HISAF_REWARD_ENV_CSV", "1") == "1":
        env.hisaf_reward_env_csv_path = metrics_dir / "hisaf_reward_envs.csv"


def _compute_step_metrics(env, reward: torch.Tensor) -> dict[str, float]:
    root_pos = env.robot.data.root_pos_w.torch
    to_goal = env.goal_pos_w[:, :2] - root_pos[:, :2]
    goal_dist = torch.norm(to_goal, dim=-1).clamp_min(1.0e-6)
    goal_dir = getattr(env, "command_dir_w", to_goal / goal_dist.unsqueeze(-1))
    lateral_dir = torch.stack((-goal_dir[:, 1], goal_dir[:, 0]), dim=-1)

    rel_obstacle_xy = env.obstacle_pos_w[:, :2] - root_pos[:, :2]
    obstacle_along_goal = torch.sum(rel_obstacle_xy * goal_dir, dim=-1)
    obstacle_lateral_signed = torch.sum(rel_obstacle_xy * lateral_dir, dim=-1)
    obstacle_lateral_to_path = torch.abs(obstacle_lateral_signed)

    obstacle_vel_xy = env.obstacle_vel_w[:, :2]
    obstacle_lateral_speed = torch.sum(obstacle_vel_xy * lateral_dir, dim=-1)
    obstacle_lateral_speed_abs = torch.abs(obstacle_lateral_speed)

    dist_to_obstacle = torch.norm(rel_obstacle_xy, dim=-1)
    is_dynamic = (env.scenario_ids == 3) | (env.scenario_ids == 4) | (env.scenario_ids == 5)
    moving_dynamic = is_dynamic & env.obstacle_active & (
        obstacle_lateral_speed_abs > float(getattr(env.cfg, "dynamic_time_min_obstacle_speed", 0.05))
    )

    obstacle_local_y = env.obstacle_pos_w[:, 1] - env.scene.env_origins[:, 1]
    path_relevant = (
        moving_dynamic
        & (obstacle_along_goal > float(getattr(env.cfg, "dynamic_time_min_along", 0.20)))
        & (obstacle_along_goal < goal_dist)
        & (obstacle_lateral_to_path < float(getattr(env.cfg, "dynamic_time_corridor_width", 1.05)))
        & (
            torch.abs(obstacle_local_y)
            <= float(env.cfg.road_width) * 0.5 + float(getattr(env.cfg, "dynamic_time_road_margin", 0.25))
        )
    )

    interaction_radius = float(getattr(env.cfg, "dynamic_interaction_radius", 2.0))
    interaction_zone = path_relevant & (dist_to_obstacle < interaction_radius)
    observe_but_not_interact = path_relevant & (~interaction_zone)

    robot_speed_along_goal = torch.sum(env.robot.data.root_lin_vel_w.torch[:, :2] * goal_dir, dim=-1).clamp_min(
        float(getattr(env.cfg, "dynamic_time_min_robot_speed", 0.25))
    )
    t_robot = obstacle_along_goal.clamp_min(0.0) / robot_speed_along_goal
    t_obstacle = obstacle_lateral_to_path / obstacle_lateral_speed_abs.clamp_min(
        float(getattr(env.cfg, "dynamic_time_min_obstacle_speed", 0.05))
    )
    time_margin = t_obstacle - t_robot

    closing = obstacle_lateral_signed * obstacle_lateral_speed < 0.0
    moving_away = obstacle_lateral_signed * obstacle_lateral_speed > 0.0

    front_state = interaction_zone & closing & (
        time_margin > float(getattr(env.cfg, "dynamic_time_front_margin_s", 0.45))
    )
    rear_state = interaction_zone & (
        moving_away | (time_margin < -float(getattr(env.cfg, "dynamic_time_rear_margin_s", 0.25)))
    )
    uncertain_state = interaction_zone & (~front_state) & (~rear_state)

    front_side_sign = torch.sign(obstacle_lateral_speed)
    rear_side_sign = -torch.sign(obstacle_lateral_speed)
    target_side_sign = torch.where(
        front_state,
        front_side_sign,
        torch.where(rear_state, rear_side_sign, torch.zeros_like(front_side_sign)),
    )

    cmd_y = env.locomotion_command_w[:, 1]
    target_side_progress = torch.clamp(cmd_y * target_side_sign, min=0.0)
    wrong_side_progress = torch.clamp(-cmd_y * target_side_sign, min=0.0)

    selected_direction_ids = getattr(
        env,
        "selected_direction_ids",
        torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
    )
    positive_y_selected = (selected_direction_ids == 2) | (selected_direction_ids == 4) | (selected_direction_ids == 5)
    negative_y_selected = (selected_direction_ids == 3) | (selected_direction_ids == 6) | (selected_direction_ids == 7)
    side_selected = positive_y_selected | negative_y_selected

    target_side_action = torch.where(target_side_sign > 0.0, positive_y_selected, negative_y_selected)
    wrong_side_action = torch.where(target_side_sign > 0.0, negative_y_selected, positive_y_selected)

    logical_radius = env.obstacle_radius_buf
    danger_dist = logical_radius + float(env.cfg.robot_safe_radius) + float(getattr(env.cfg, "dynamic_danger_margin", 0.55))
    danger_zone = interaction_zone & (dist_to_obstacle < danger_dist)

    near_radius = float(getattr(env.cfg, "dynamic_near_danger_radius", 0.7))
    near_danger = path_relevant & (dist_to_obstacle < near_radius)

    forward_selected = (selected_direction_ids == 0) | (selected_direction_ids == 4) | (selected_direction_ids == 6)
    left_selected = positive_y_selected
    right_selected = negative_y_selected
    stop_selected = selected_direction_ids == 8

    to_goal_b = env._world_xy_to_base_xy(to_goal)
    heading_error_abs = torch.abs(torch.atan2(to_goal_b[:, 1], to_goal_b[:, 0]))
    update_mask = getattr(
        env,
        "locomotion_command_update_mask",
        torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
    )

    far_lateral_motion = torch.abs(env.locomotion_command_w[:, 1]) * observe_but_not_interact.float()

    return {
        "episode_step_mean": _scalar(env.episode_length_buf.float()),
        "scenario_mean": _scalar(env.scenario_ids.float()),
        "scenario_static_danger_start_rate": _scalar((env.scenario_ids == 6).float().mean()),
        "scenario_clear_straight_strict_rate": _scalar((env.scenario_ids == 7).float().mean()),
        "scenario_dynamic_algo_risk_rate": _scalar((env.scenario_ids == 8).float().mean()),
        "cold_start_fill_count": float(getattr(env, "hisaf_cold_start_fill_count", 0.0)),
        "radar_history_pending_rate": float(getattr(env, "hisaf_radar_pending_rate_last", 0.0)),
        "reward_mean": _scalar(reward.mean()),
        "reward_min": _scalar(reward.min()),
        "reward_max": _scalar(reward.max()),
        "reward_p50": _scalar(torch.quantile(reward.detach().float(), 0.50)),
        "reward_p90": _scalar(torch.quantile(reward.detach().float(), 0.90)),
        "reward_p99": _scalar(torch.quantile(reward.detach().float(), 0.99)),
        "reward_nonfinite_count": _scalar((~torch.isfinite(reward)).float().sum()),
        "reward_extreme_count": _scalar((torch.abs(reward.detach().float()) > 1.0e4).float().sum()),
        "goal_dist_mean": _scalar(goal_dist.mean()),
        "obstacle_dist_mean": _scalar(dist_to_obstacle.mean()),
        "obstacle_dist_min": _scalar(dist_to_obstacle.min()),
        "dynamic_active_rate": _scalar(moving_dynamic.float().mean()),
        "path_relevant_rate": _scalar(path_relevant.float().mean()),
        "observe_but_not_interact_rate": _scalar(observe_but_not_interact.float().mean()),
        "interaction_zone_rate": _scalar(interaction_zone.float().mean()),
        "front_state_rate": _scalar(front_state.float().mean()),
        "rear_state_rate": _scalar(rear_state.float().mean()),
        "uncertain_state_rate": _scalar(uncertain_state.float().mean()),
        "danger_zone_rate": _scalar(danger_zone.float().mean()),
        "near_danger_rate": _scalar(near_danger.float().mean()),
        "target_side_progress_mean": _scalar((target_side_progress * interaction_zone.float()).mean()),
        "wrong_side_progress_mean": _scalar((wrong_side_progress * interaction_zone.float()).mean()),
        "target_side_action_rate": _scalar((target_side_action.float() * interaction_zone.float()).mean()),
        "wrong_side_action_rate": _scalar((wrong_side_action.float() * interaction_zone.float()).mean()),
        "far_lateral_action_rate": _scalar((side_selected.float() * observe_but_not_interact.float()).mean()),
        "far_lateral_motion_mean": _scalar(far_lateral_motion.mean()),
        "cmd_vx_mean": _scalar(env.locomotion_command_w[:, 0].mean()),
        "cmd_vy_mean": _scalar(env.locomotion_command_w[:, 1].mean()),
        "cmd_wz_mean": _scalar(env.locomotion_command_w[:, 2].mean()),
        "cmd_wz_abs_mean": _scalar(torch.abs(env.locomotion_command_w[:, 2]).mean()),
        "heading_error_abs_mean": _scalar(heading_error_abs.mean()),
        "command_update_rate": _scalar(update_mask.float().mean()),
        "selected_forward_rate": _scalar(forward_selected.float().mean()),
        "selected_left_rate": _scalar(left_selected.float().mean()),
        "selected_right_rate": _scalar(right_selected.float().mean()),
        "selected_stop_rate": _scalar(stop_selected.float().mean()),
    }


def _write_iteration_csv(env, row: dict[str, float]) -> None:
    csv_path = getattr(env, "hisaf_metrics_csv_path", None)
    if csv_path is None:
        return

    write_header = not Path(csv_path).exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_METRIC_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _write_reward_env_csv(env, iteration: int, env_step_start: int, env_step_end: int, rollout_steps: int) -> None:
    reward_env_path = getattr(env, "hisaf_reward_env_csv_path", None)
    if reward_env_path is None:
        return
    accum = getattr(env, "hisaf_iter_reward_env_accum", None)
    count = int(getattr(env, "hisaf_iter_accum_count", 0))
    if accum is None or count <= 0:
        return

    reward_avg = (accum / float(count)).detach().float().cpu().tolist()
    fieldnames = ["iteration", "env_step_start", "env_step_end", "rollout_steps"] + [
        f"env_{i:04d}" for i in range(len(reward_avg))
    ]
    write_header = not Path(reward_env_path).exists()
    with open(reward_env_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "iteration": iteration,
                "env_step_start": env_step_start,
                "env_step_end": env_step_end,
                "rollout_steps": rollout_steps,
                **{f"env_{i:04d}": v for i, v in enumerate(reward_avg)},
            }
        )


@torch.no_grad()
def update_hisaf_metrics(env, reward: torch.Tensor) -> None:
    if os.environ.get("HISAF_METRICS_ENABLE", "0") != "1":
        return

    env.hisaf_env_step = int(getattr(env, "hisaf_env_step", 0)) + 1
    rollout_steps = int(getattr(env, "hisaf_iter_rollout_steps", _rollout_steps()))
    env.hisaf_iter_rollout_steps = rollout_steps

    step_row = _compute_step_metrics(env, reward)

    if getattr(env, "hisaf_iter_metric_accum", None) is None:
        env.hisaf_iter_metric_accum = {k: 0.0 for k in step_row.keys()}
        env.hisaf_iter_reward_env_accum = torch.zeros_like(reward.detach().float())
        env.hisaf_iter_accum_count = 0

    for k, v in step_row.items():
        env.hisaf_iter_metric_accum[k] += float(v)

    env.hisaf_iter_reward_env_accum += reward.detach().float()
    env.hisaf_iter_accum_count += 1

    # Keep TensorBoard / skrl logs step-level, but CSV files are iter-level.
    log = env.extras.setdefault("log", {}) if hasattr(env, "extras") else {}
    for k, v in step_row.items():
        log[f"hisaf/{k}"] = v

    if env.hisaf_env_step % rollout_steps != 0:
        return

    iteration = env.hisaf_env_step // rollout_steps
    count = max(int(env.hisaf_iter_accum_count), 1)
    env_step_start = env.hisaf_env_step - count + 1
    env_step_end = env.hisaf_env_step

    row = {
        "iteration": int(iteration),
        "env_step_start": int(env_step_start),
        "env_step_end": int(env_step_end),
        "rollout_steps": int(rollout_steps),
    }
    for k in _METRIC_FIELDS:
        if k in row:
            continue
        if k in env.hisaf_iter_metric_accum:
            row[k] = env.hisaf_iter_metric_accum[k] / float(count)

    done_count = float(getattr(env, "hisaf_done_count", 0.0))
    denom = max(done_count, 1.0)
    row["done_count"] = done_count
    row["success_rate"] = float(getattr(env, "hisaf_success_count", 0.0)) / denom
    row["collision_done_rate"] = float(getattr(env, "hisaf_collision_count", 0.0)) / denom
    row["out_of_road_done_rate"] = float(getattr(env, "hisaf_out_of_road_count", 0.0)) / denom
    row["fall_done_rate"] = float(getattr(env, "hisaf_fall_count", 0.0)) / denom
    row["timeout_done_rate"] = float(getattr(env, "hisaf_timeout_count", 0.0)) / denom
    row["mean_goal_dist_on_done"] = float(getattr(env, "hisaf_goal_dist_done_sum", 0.0)) / denom
    row["episode_length_on_done_mean"] = float(getattr(env, "hisaf_episode_length_done_sum", 0.0)) / denom

    _write_iteration_csv(env, row)
    _write_reward_env_csv(env, int(iteration), int(env_step_start), int(env_step_end), int(rollout_steps))

    # Reset per-iteration done/cold-start counters.
    env.hisaf_done_count = 0.0
    env.hisaf_success_count = 0.0
    env.hisaf_collision_count = 0.0
    env.hisaf_out_of_road_count = 0.0
    env.hisaf_fall_count = 0.0
    env.hisaf_timeout_count = 0.0
    env.hisaf_goal_dist_done_sum = 0.0
    env.hisaf_episode_length_done_sum = 0.0
    env.hisaf_cold_start_fill_count = 0.0

    env.hisaf_iter_metric_accum = {k: 0.0 for k in step_row.keys()}
    env.hisaf_iter_reward_env_accum = torch.zeros_like(reward.detach().float())
    env.hisaf_iter_accum_count = 0
