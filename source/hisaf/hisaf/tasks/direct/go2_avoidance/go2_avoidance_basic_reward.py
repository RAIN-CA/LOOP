from __future__ import annotations

import torch

def _circle_overlap_area(distance: torch.Tensor, r1: torch.Tensor | float, r2: torch.Tensor | float) -> torch.Tensor:
    """Exact overlap area between two circles.

    Returns area in m^2. Supports tensor distance and scalar/tensor radii.
    """
    d = distance.clamp_min(1.0e-6)
    if not torch.is_tensor(r1):
        r1 = torch.full_like(d, float(r1))
    else:
        r1 = r1.to(device=d.device, dtype=d.dtype)
    if not torch.is_tensor(r2):
        r2 = torch.full_like(d, float(r2))
    else:
        r2 = r2.to(device=d.device, dtype=d.dtype)

    # No overlap.
    no_overlap = d >= (r1 + r2)

    # One circle fully inside the other.
    min_r = torch.minimum(r1, r2)
    max_r = torch.maximum(r1, r2)
    full_overlap = d <= (max_r - min_r).clamp_min(0.0)

    # Partial overlap.
    cos1 = torch.clamp((d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1.clamp_min(1.0e-6)), -1.0, 1.0)
    cos2 = torch.clamp((d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2.clamp_min(1.0e-6)), -1.0, 1.0)
    part1 = r1 * r1 * torch.acos(cos1)
    part2 = r2 * r2 * torch.acos(cos2)
    heron = torch.clamp(
        (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2),
        min=0.0,
    )
    partial = part1 + part2 - 0.5 * torch.sqrt(heron)

    full = torch.pi * min_r * min_r
    area = torch.where(no_overlap, torch.zeros_like(d), torch.where(full_overlap, full, partial))
    return area




def compute_basic_abs_reward(env) -> torch.Tensor:
    """Basic ABS-style reward for current HiSAF stage.

    This intentionally disables the previous state-splitting / dynamic-hazard /
    recenter / directional-avoidance shaping terms.

    Kept terms:
        - dense progress toward goal
        - dense goal-distance reduction
        - small time penalty
        - obstacle proximity / collision penalty
        - off-road penalty
        - fall penalty
        - terminal goal bonus
        - mild goal-distance cost

    This is meant as a cleaner reward baseline for the 5-step predictive
    transformer stage.
    """

    cfg = env.cfg
    root_pos = env.robot.data.root_pos_w.torch

    env._compute_goal_command()

    to_goal_w = env.goal_pos_w[:, :2] - root_pos[:, :2]
    goal_dist = torch.norm(to_goal_w, dim=-1).clamp_min(1.0e-6)

    prev_root_pos = env.last_robot_pos_w.clone()
    movement = root_pos[:, :2] - prev_root_pos[:, :2]
    progress = torch.sum(movement * env.command_dir_w, dim=-1)
    goal_dist_delta = env.prev_goal_dist - goal_dist
    prev_local_y = prev_root_pos[:, 1] - env.scene.env_origins[:, 1]

    env.last_robot_pos_w[:] = root_pos
    env.prev_goal_dist[:] = goal_dist
    env.progress_buf += progress

    dist_to_obstacle = torch.norm((env.obstacle_pos_w - root_pos)[:, :2], dim=-1)
    is_baseline = env.scenario_ids == 0
    obstacle_considered = (~is_baseline) & env.obstacle_active

    logical_radius = env.obstacle_radius_buf
    collision_distance = logical_radius + float(cfg.robot_safe_radius) * 0.5
    collision = obstacle_considered & (dist_to_obstacle < collision_distance)

    safe_dist = logical_radius + float(cfg.safety_margin) + float(cfg.robot_safe_radius) + 0.30
    proximity_penalty = torch.clamp(safe_dist - dist_to_obstacle, min=0.0) / safe_dist.clamp_min(1.0e-6)
    proximity_penalty = proximity_penalty * obstacle_considered.float()

    local_y = root_pos[:, 1] - env.scene.env_origins[:, 1]
    out_of_road = torch.abs(local_y) > float(cfg.road_width) * 0.5

    fall_down = root_pos[:, 2] < float(cfg.fall_height_threshold)
    reached_goal = goal_dist < float(cfg.reached_goal_radius)

    # ------------------------------------------------------------
    # Dynamic crossing extension with interaction-zone gating.
    #
    # Design:
    # - Observe-but-far zone: dynamic obstacle is path-relevant but farther
    #   than dynamic_interaction_radius. Encourage goal progress and discourage
    #   early lateral drift.
    # - Interaction zone: dist_to_obstacle < dynamic_interaction_radius.
    #   Activate time-aware front/rear pass reward.
    # - Near danger zone: dist_to_obstacle < dynamic_near_danger_radius.
    #   Strong continuous soft penalty, but not a hard terminal threshold.
    # ------------------------------------------------------------
    is_dynamic = (env.scenario_ids == 3) | (env.scenario_ids == 4) | (env.scenario_ids == 5) | (env.scenario_ids == 8)

    rel_obstacle_xy = env.obstacle_pos_w[:, :2] - root_pos[:, :2]
    goal_dir = env.command_dir_w
    lateral_dir = torch.stack((-goal_dir[:, 1], goal_dir[:, 0]), dim=-1)

    obstacle_along_goal = torch.sum(rel_obstacle_xy * goal_dir, dim=-1)
    obstacle_lateral_signed = torch.sum(rel_obstacle_xy * lateral_dir, dim=-1)
    obstacle_lateral_to_path = torch.abs(obstacle_lateral_signed)
    obstacle_local_y = env.obstacle_pos_w[:, 1] - env.scene.env_origins[:, 1]

    obstacle_vel_xy = env.obstacle_vel_w[:, :2]
    obstacle_lateral_speed = torch.sum(obstacle_vel_xy * lateral_dir, dim=-1)
    obstacle_lateral_speed_abs = torch.abs(obstacle_lateral_speed)

    moving_dynamic = is_dynamic & env.obstacle_active & (
        obstacle_lateral_speed_abs > float(cfg.dynamic_time_min_obstacle_speed)
    )

    path_relevant_state = (
        moving_dynamic
        & (obstacle_along_goal > float(cfg.dynamic_time_min_along))
        & (obstacle_along_goal < goal_dist)
        & (obstacle_lateral_to_path < float(cfg.dynamic_time_corridor_width))
        & (torch.abs(obstacle_local_y) <= float(cfg.road_width) * 0.5 + float(cfg.dynamic_time_road_margin))
        & (~reached_goal)
    )

    interaction_radius = float(cfg.dynamic_interaction_radius)
    interaction_zone = path_relevant_state & (dist_to_obstacle < interaction_radius)
    observe_but_not_interact = path_relevant_state & (~interaction_zone)

    robot_vel_xy = env.robot.data.root_lin_vel_w.torch[:, :2]
    robot_speed_along_goal = torch.sum(robot_vel_xy * goal_dir, dim=-1).clamp_min(
        float(cfg.dynamic_time_min_robot_speed)
    )
    t_robot_to_cross = obstacle_along_goal.clamp_min(0.0) / robot_speed_along_goal
    t_obstacle_to_path = obstacle_lateral_to_path / obstacle_lateral_speed_abs.clamp_min(
        float(cfg.dynamic_time_min_obstacle_speed)
    )

    obstacle_closing_path = obstacle_lateral_signed * obstacle_lateral_speed < 0.0
    obstacle_moving_away = obstacle_lateral_signed * obstacle_lateral_speed > 0.0
    time_margin = t_obstacle_to_path - t_robot_to_cross

    front_state = interaction_zone & obstacle_closing_path & (
        time_margin > float(cfg.dynamic_time_front_margin_s)
    )
    rear_state = interaction_zone & (
        obstacle_moving_away | (time_margin < -float(cfg.dynamic_time_rear_margin_s))
    )
    uncertain_state = interaction_zone & (~front_state) & (~rear_state)

    front_side_sign = torch.sign(obstacle_lateral_speed)
    rear_side_sign = -torch.sign(obstacle_lateral_speed)
    target_side_sign = torch.where(
        front_state,
        front_side_sign,
        torch.where(rear_state, rear_side_sign, torch.zeros_like(front_side_sign)),
    )
    has_target_side = target_side_sign != 0.0

    step_scale = max(float(cfg.dynamic_time_step_scale), 1.0e-6)
    movement_lateral = torch.sum(movement * lateral_dir, dim=-1)
    movement_lateral_abs = torch.abs(movement_lateral)

    target_side_progress = torch.clamp(movement_lateral * target_side_sign / step_scale, min=0.0, max=1.0)
    wrong_side_progress = torch.clamp(-movement_lateral * target_side_sign / step_scale, min=0.0, max=1.0)

    target_y = target_side_sign * float(cfg.dynamic_time_target_y_abs)
    prev_dist_to_target_lane = torch.abs(prev_local_y - target_y)
    curr_dist_to_target_lane = torch.abs(local_y - target_y)
    target_lane_approach = torch.clamp(
        (prev_dist_to_target_lane - curr_dist_to_target_lane) / step_scale,
        min=0.0,
        max=1.0,
    )

    positive_y_selected = (
        (env.selected_direction_ids == 2)
        | (env.selected_direction_ids == 4)
        | (env.selected_direction_ids == 5)
    )
    negative_y_selected = (
        (env.selected_direction_ids == 3)
        | (env.selected_direction_ids == 6)
        | (env.selected_direction_ids == 7)
    )
    side_action_selected = positive_y_selected | negative_y_selected

    target_side_action = torch.where(target_side_sign > 0.0, positive_y_selected, negative_y_selected)
    wrong_side_action = torch.where(target_side_sign > 0.0, negative_y_selected, positive_y_selected)

    # Outside the 2m interaction zone, do not reward early side avoidance.
    far_goal_progress_reward = observe_but_not_interact.float() * torch.clamp(
        progress / step_scale,
        min=0.0,
        max=1.0,
    )
    far_lateral_action_penalty = observe_but_not_interact.float() * side_action_selected.float()
    far_lateral_motion_penalty = observe_but_not_interact.float() * torch.clamp(
        movement_lateral_abs / step_scale,
        min=0.0,
        max=1.0,
    )

    # Inside interaction zone, activate time-aware crossing reward.
    dynamic_time_side_reward = has_target_side.float() * (
        float(cfg.reward_dynamic_time_side_weight) * target_side_progress
        + float(cfg.reward_dynamic_time_side_approach_weight) * target_lane_approach
        + float(cfg.reward_dynamic_time_side_action_weight) * target_side_action.float()
    )
    dynamic_wrong_side_penalty = has_target_side.float() * (
        float(cfg.reward_dynamic_wrong_side_penalty_weight) * wrong_side_progress
        + float(cfg.reward_dynamic_wrong_side_action_penalty) * wrong_side_action.float()
    )

    danger_dist = logical_radius + float(cfg.robot_safe_radius) + float(cfg.dynamic_danger_margin)
    danger_ratio = torch.clamp(
        (danger_dist - dist_to_obstacle) / danger_dist.clamp_min(1.0e-6),
        min=0.0,
        max=1.0,
    )
    danger_power = max(float(cfg.dynamic_danger_penalty_power), 1.0)

    # Limit dynamic danger pressure to the interaction zone to prevent early
    # evasive drift before the robot reaches the crossing region.
    dynamic_danger_gate = interaction_zone if bool(cfg.dynamic_danger_path_only) else moving_dynamic
    dynamic_danger_zone_penalty = dynamic_danger_gate.float() * torch.pow(danger_ratio, danger_power)
    dynamic_uncertain_danger_zone_penalty = uncertain_state.float() * torch.pow(danger_ratio, danger_power)

    near_danger_radius = float(cfg.dynamic_near_danger_radius)
    near_danger_ratio = torch.clamp(
        (near_danger_radius - dist_to_obstacle) / max(near_danger_radius, 1.0e-6),
        min=0.0,
        max=1.0,
    )
    near_danger_power = max(float(cfg.dynamic_near_danger_power), 1.0)
    near_danger_penalty = path_relevant_state.float() * torch.pow(near_danger_ratio, near_danger_power)

    # ------------------------------------------------------------
    # Scenario 6: static danger-start escape.
    # If the robot starts close to a static obstacle, first reward backing away
    # and increasing obstacle distance. Once escaped, normal progress/avoidance
    # rewards take over.
    # ------------------------------------------------------------
    is_static_danger_start = env.scenario_ids == 6
    prev_dist_to_obstacle = torch.norm((env.obstacle_pos_w - prev_root_pos)[:, :2], dim=-1)
    obstacle_dist_delta = dist_to_obstacle - prev_dist_to_obstacle
    # Optionally extend backward-escape shaping (originally scenario-6 only) to dynamic
    # obstacles closing on the path from the front. Gated by a cfg flag so the default
    # reward (flag False) is byte-for-byte unchanged.
    _dyn_backward = bool(getattr(cfg, "reward_dynamic_backward_escape_enabled", False))
    _dyn_escape_gate = (front_state & (dist_to_obstacle < float(cfg.static_danger_escape_radius))) if _dyn_backward else torch.zeros_like(is_static_danger_start)
    in_static_escape_zone = (
        (is_static_danger_start | _dyn_escape_gate)
        & env.obstacle_active
        & (dist_to_obstacle < float(cfg.static_danger_escape_radius))
        & (~reached_goal)
    )
    backward_selected = (
        (env.selected_direction_ids == 1)
        | (env.selected_direction_ids == 5)
        | (env.selected_direction_ids == 7)
    )
    forward_selected = (
        (env.selected_direction_ids == 0)
        | (env.selected_direction_ids == 4)
        | (env.selected_direction_ids == 6)
    )
    stop_selected = env.selected_direction_ids == 8
    static_escape_distance_reward = in_static_escape_zone.float() * torch.clamp(
        obstacle_dist_delta / step_scale,
        min=0.0,
        max=1.0,
    )
    static_escape_backward_reward = in_static_escape_zone.float() * backward_selected.float()
    static_escape_forward_penalty = in_static_escape_zone.float() * forward_selected.float()
    static_escape_stop_penalty = in_static_escape_zone.float() * stop_selected.float()

    # ------------------------------------------------------------
    # Scenario 7: clear straight strict road.
    # No obstacle. Reward straight forward motion, penalize lateral/yaw drift and
    # stricter road boundary violations.
    # ------------------------------------------------------------
    is_clear_straight_strict = env.scenario_ids == 7
    strict_out_of_road = torch.abs(local_y) > float(cfg.strict_clear_road_half_width)
    max_vx = max(float(cfg.max_command_vx), 1.0e-6)
    max_vy = max(float(cfg.max_command_vy), 1.0e-6)
    max_wz = max(float(cfg.max_command_wz), 1.0e-6)
    clear_straight_forward_reward = is_clear_straight_strict.float() * torch.clamp(
        env.locomotion_command_w[:, 0] / max_vx,
        min=0.0,
        max=1.0,
    )
    clear_straight_center_penalty = is_clear_straight_strict.float() * torch.clamp(
        torch.abs(local_y) / max(float(cfg.strict_clear_road_half_width), 1.0e-6),
        min=0.0,
        max=2.0,
    )
    clear_straight_lateral_action_penalty = is_clear_straight_strict.float() * (
        side_action_selected.float()
        + torch.clamp(torch.abs(env.locomotion_command_w[:, 1]) / max_vy, min=0.0, max=1.0)
    )
    clear_straight_yaw_penalty = is_clear_straight_strict.float() * torch.clamp(
        torch.abs(env.locomotion_command_w[:, 2]) / max_wz,
        min=0.0,
        max=1.0,
    )
    clear_strict_road_penalty = is_clear_straight_strict.float() * strict_out_of_road.float()

    # ------------------------------------------------------------
    # Scenario 8 / dynamic auxiliary algorithmic risk reward.
    # Predict two candidate paths (left/right) over a 2s horizon and compare
    # circle-overlap area with the moving obstacle. Low-risk side is rewarded;
    # high-risk side is mildly penalized.
    # ------------------------------------------------------------
    risk_state = (
        is_dynamic
        & env.obstacle_active
        & path_relevant_state
        & (t_robot_to_cross < float(cfg.algo_risk_horizon_s))
        & (~reached_goal)
    )
    dt_s = max(float(cfg.algo_risk_dt_s), 1.0e-3)
    horizon_s = max(float(cfg.algo_risk_horizon_s), dt_s)
    n_steps = max(1, int(round(horizon_s / dt_s)))
    times = torch.arange(1, n_steps + 1, device=root_pos.device, dtype=root_pos.dtype) * dt_s

    robot_radius = float(cfg.algo_robot_radius)
    obs_radius = logical_radius
    candidate_forward_speed = torch.clamp(
        torch.sum(env.robot.data.root_lin_vel_w.torch[:, :2] * goal_dir, dim=-1),
        min=float(cfg.dynamic_time_min_robot_speed),
        max=float(cfg.max_command_vx),
    )
    candidate_lateral_speed = float(cfg.algo_candidate_lateral_speed)

    left_vel = goal_dir * candidate_forward_speed.unsqueeze(-1) + lateral_dir * candidate_lateral_speed
    right_vel = goal_dir * candidate_forward_speed.unsqueeze(-1) - lateral_dir * candidate_lateral_speed

    left_risk = torch.zeros_like(dist_to_obstacle)
    right_risk = torch.zeros_like(dist_to_obstacle)
    start_xy = root_pos[:, :2]
    obs_start_xy = env.obstacle_pos_w[:, :2]
    for t in times:
        obs_future = obs_start_xy + obstacle_vel_xy * t
        left_future = start_xy + left_vel * t
        right_future = start_xy + right_vel * t
        left_dist = torch.norm(left_future - obs_future, dim=-1)
        right_dist = torch.norm(right_future - obs_future, dim=-1)
        left_area = _circle_overlap_area(left_dist, robot_radius, obs_radius)
        right_area = _circle_overlap_area(right_dist, robot_radius, obs_radius)
        left_risk = torch.maximum(left_risk, left_area)
        right_risk = torch.maximum(right_risk, right_area)

    norm_area = torch.pi * min(robot_radius, float(cfg.obstacle_radius_max)) ** 2
    left_risk_norm = torch.clamp(left_risk / max(norm_area, 1.0e-6), min=0.0, max=1.0)
    right_risk_norm = torch.clamp(right_risk / max(norm_area, 1.0e-6), min=0.0, max=1.0)
    risk_diff = torch.abs(left_risk_norm - right_risk_norm)

    left_low_risk = left_risk_norm + float(cfg.algo_risk_margin) < right_risk_norm
    right_low_risk = right_risk_norm + float(cfg.algo_risk_margin) < left_risk_norm

    selected_low_risk_side = (left_low_risk & positive_y_selected) | (right_low_risk & negative_y_selected)
    selected_high_risk_side = (left_low_risk & negative_y_selected) | (right_low_risk & positive_y_selected)

    algo_low_risk_reward = risk_state.float() * selected_low_risk_side.float() * torch.clamp(risk_diff, 0.0, 1.0)
    algo_high_risk_penalty = risk_state.float() * selected_high_risk_side.float() * torch.clamp(risk_diff, 0.0, 1.0)
    algo_risk_difference_reward = risk_state.float() * torch.clamp(risk_diff, 0.0, 1.0)

    # --- Danger-gated progress decay (cfg-flagged; default off = unchanged) ------
    # In-danger the dense progress/goal drive is scaled down so avoidance terms can
    # dominate; outside danger it returns to full strength (anti-conservatism guard).
    if bool(getattr(cfg, "reward_danger_progress_decay_enabled", False)):
        _decay = float(getattr(cfg, "reward_danger_progress_decay", 0.75))
        # Danger by SURFACE distance, not centre distance: subtract the obstacle's
        # physical radius and the robot's collision radius so that touching the surface
        # (surface_dist~=0) yields danger=1. Using centre distance let danger cap at
        # ~0.675 at contact, so grazing stayed "cheap" and the robot hugged obstacles.
        _obs_r = float(getattr(cfg, "obstacle_physical_radius", 0.35))
        _rob_r = float(getattr(cfg, "robot_collision_radius", 0.30))
        # Moving-obstacle danger: reaches danger_reach_moving (0.5 m) out from the
        # obstacle SURFACE. surface_dist=0 -> danger=1, decays to 0 at 0.5 m gap.
        _reach_mov = float(getattr(cfg, "danger_reach_moving", 0.5))
        _surface_dist = dist_to_obstacle - _obs_r - _rob_r
        # RELAXED gate: the old front_state gate almost never fired (danger ~0.001), so
        # the robot never slowed near obstacles. Gate instead on "obstacle considered
        # and not behind us (along_goal>0)" so any nearby obstacle ahead -- moving,
        # stopped (scenario 15), or static -- triggers danger when physically close.
        _danger_gate = obstacle_considered & (obstacle_along_goal > 0.0)
        _danger_mov = _danger_gate.float() * torch.clamp(
            (_reach_mov - _surface_dist) / max(_reach_mov, 1.0e-6),
            min=0.0, max=1.0,
        )
        # Distractor danger: small 0.1 m reach, capped low; only active cylinders.
        _danger_dis = torch.zeros_like(_danger_mov)
        if bool(getattr(cfg, "distractor_enabled", False)) and hasattr(env, "distractor_pos_w"):
            _dis_r = float(getattr(cfg, "distractor_physical_radius", 0.30))
            _reach_dis = float(getattr(cfg, "danger_reach_distractor", 0.1))
            _cap_dis = float(getattr(cfg, "danger_distractor_cap", 0.3))
            _rob_xy = root_pos[:, :2].unsqueeze(1)
            _dis_xy = env.distractor_pos_w[:, :, :2]
            _dis_center_dist = torch.norm(_dis_xy - _rob_xy, dim=-1)
            _dis_surface = _dis_center_dist - _dis_r - _rob_r
            _dis_score = torch.clamp(
                (_reach_dis - _dis_surface) / max(_reach_dis, 1.0e-6),
                min=0.0, max=1.0,
            )
            _dis_score = _dis_score * env.distractor_active.float()
            _danger_dis = _cap_dis * _dis_score.max(dim=1).values
        _danger = torch.maximum(_danger_mov, _danger_dis)
        _progress_scale = 1.0 - _danger * _decay
        env._log_danger_mov_mean = _danger_mov.mean()
        env._log_danger_dis_mean = _danger_dis.mean()
        env._log_danger_mean = _danger.mean()
        env._log_progress_scale_mean = _progress_scale.mean()
    else:
        _progress_scale = torch.ones_like(progress)
        env._log_danger_mov_mean = torch.zeros((), device=progress.device)
        env._log_danger_dis_mean = torch.zeros((), device=progress.device)
        env._log_danger_mean = torch.zeros((), device=progress.device)
        env._log_progress_scale_mean = torch.ones((), device=progress.device)

    reward = (
        float(cfg.reward_progress_weight) * progress * _progress_scale
        + float(cfg.reward_goal_distance_delta_weight) * goal_dist_delta * _progress_scale
        - float(cfg.reward_goal_distance_weight) * (goal_dist / max(float(cfg.goal_x), 1.0))
        - float(cfg.reward_time_penalty)
        - float(cfg.reward_proximity_weight) * proximity_penalty
        - float(cfg.reward_collision_weight) * collision.float()
        - float(cfg.reward_out_of_road_weight) * out_of_road.float()
        - float(cfg.reward_fall_weight) * fall_down.float()
        + float(cfg.reward_reached_goal_weight) * reached_goal.float()
        + float(cfg.reward_far_goal_progress_weight) * far_goal_progress_reward
        - float(cfg.reward_far_lateral_action_penalty) * far_lateral_action_penalty
        - float(cfg.reward_far_lateral_motion_penalty) * far_lateral_motion_penalty
        + dynamic_time_side_reward
        - dynamic_wrong_side_penalty
        - float(cfg.reward_dynamic_danger_zone_weight) * dynamic_danger_zone_penalty
        - float(cfg.reward_dynamic_uncertain_danger_zone_weight) * dynamic_uncertain_danger_zone_penalty
        - float(cfg.reward_near_danger_weight) * near_danger_penalty
        + float(cfg.reward_static_danger_backward_weight) * static_escape_backward_reward
        + float(cfg.reward_static_danger_distance_increase_weight) * static_escape_distance_reward
        - float(cfg.reward_static_danger_forward_penalty) * static_escape_forward_penalty
        - float(cfg.reward_static_danger_stop_penalty) * static_escape_stop_penalty
        + float(cfg.reward_clear_straight_vx_weight) * clear_straight_forward_reward
        - float(cfg.reward_clear_straight_center_weight) * clear_straight_center_penalty
        - float(cfg.reward_clear_straight_lateral_action_penalty) * clear_straight_lateral_action_penalty
        - float(cfg.reward_clear_straight_yaw_penalty) * clear_straight_yaw_penalty
        - float(cfg.reward_clear_strict_road_penalty) * clear_strict_road_penalty
        + float(cfg.reward_algo_low_risk_side_weight) * algo_low_risk_reward
        - float(cfg.reward_algo_high_risk_side_penalty) * algo_high_risk_penalty
        + float(cfg.reward_algo_risk_difference_weight) * algo_risk_difference_reward
    )

    return reward



def compute_multidynamic_stage_b_basic_reward(env) -> torch.Tensor:
    """Stage-B reward for MultiDynamic fine-tuning.

    This reward intentionally keeps only the base navigation terms:
        - dense forward/progress-to-goal reward
        - goal-distance reduction
        - mild goal-distance cost
        - small time penalty
        - nearest-obstacle proximity penalty
        - collision penalty
        - out-of-road penalty
        - fall penalty
        - terminal goal bonus

    It does not use dynamic timing, near-danger shaping, low-risk side shaping,
    interaction-zone shaping, recenter shaping, or action-side labels.
    """

    cfg = env.cfg
    root_pos = env.robot.data.root_pos_w.torch

    env._compute_goal_command()

    to_goal_w = env.goal_pos_w[:, :2] - root_pos[:, :2]
    goal_dist = torch.norm(to_goal_w, dim=-1).clamp_min(1.0e-6)

    prev_root_pos = env.last_robot_pos_w.clone()
    movement = root_pos[:, :2] - prev_root_pos[:, :2]
    progress = torch.sum(movement * env.command_dir_w, dim=-1)
    goal_dist_delta = env.prev_goal_dist - goal_dist

    env.last_robot_pos_w[:] = root_pos
    env.prev_goal_dist[:] = goal_dist
    env.progress_buf += progress

    # ------------------------------------------------------------
    # Obstacle terms.
    #
    # MultiDynamic uses all active obstacle centers and takes the nearest one.
    # This preserves the same observation/action interface while making the
    # safety signal depend on every active moving obstacle.
    # ------------------------------------------------------------
    use_multi = bool(getattr(env, "multi_dynamic_enabled", False)) and hasattr(env, "multi_obstacle_pos_w")

    if use_multi:
        active = env.multi_obstacle_active
        if hasattr(env, "_multi_dynamic_scenario_mask"):
            active = active & env._multi_dynamic_scenario_mask()[:, None]

        dist_all = torch.norm(env.multi_obstacle_pos_w[:, :, :2] - root_pos[:, None, :2], dim=-1)
        huge = torch.full_like(dist_all, 1.0e6)
        dist_masked = torch.where(active, dist_all, huge)

        dist_to_obstacle, nearest_idx = dist_masked.min(dim=1)
        obstacle_considered = active.any(dim=1)

        logical_radius = env.multi_obstacle_radius_buf.gather(
            1, nearest_idx.unsqueeze(1)
        ).squeeze(1)
    else:
        dist_to_obstacle = torch.norm((env.obstacle_pos_w - root_pos)[:, :2], dim=-1)
        is_baseline = env.scenario_ids == 0
        obstacle_considered = (~is_baseline) & env.obstacle_active
        logical_radius = env.obstacle_radius_buf

    collision_distance = logical_radius + float(cfg.robot_safe_radius) * 0.5
    collision = obstacle_considered & (dist_to_obstacle < collision_distance)

    safe_dist = logical_radius + float(cfg.safety_margin) + float(cfg.robot_safe_radius) + 0.30
    proximity_penalty = torch.clamp(safe_dist - dist_to_obstacle, min=0.0) / safe_dist.clamp_min(1.0e-6)
    proximity_penalty = proximity_penalty * obstacle_considered.float()

    local_y = root_pos[:, 1] - env.scene.env_origins[:, 1]
    out_of_road = torch.abs(local_y) > float(cfg.road_width) * 0.5

    fall_down = root_pos[:, 2] < float(cfg.fall_height_threshold)
    reached_goal = goal_dist < float(cfg.reached_goal_radius)

    reward = (
        float(cfg.reward_progress_weight) * progress
        + float(cfg.reward_goal_distance_delta_weight) * goal_dist_delta
        - float(cfg.reward_goal_distance_weight) * (goal_dist / max(float(cfg.goal_x), 1.0))
        - float(cfg.reward_time_penalty)
        - float(cfg.reward_proximity_weight) * proximity_penalty
        - float(cfg.reward_collision_weight) * collision.float()
        - float(cfg.reward_out_of_road_weight) * out_of_road.float()
        - float(cfg.reward_fall_weight) * fall_down.float()
        + float(cfg.reward_reached_goal_weight) * reached_goal.float()
    )

    return reward



def compute_multidynamic_stage_b_flexible_single_anchor_reward(env) -> torch.Tensor:
    """Flexible Stage-B reward with single-obstacle anchor and multi-obstacle rear-pass guidance.

    Design goals:
        1. keep the basic goal-reaching objective,
        2. reduce reward-level out-of-road pressure while keeping terminal safety unchanged,
        3. preserve single-obstacle avoidance behavior on scenarios 1-8,
        4. for multi-obstacle scenarios, select the primary risk obstacle and prefer passing
           behind its motion direction instead of crossing in front of it.

    This function does not modify observations, actions, scene assets, termination, or
    IsaacLab simulation buffers. It only changes reward shaping.
    """

    cfg = env.cfg
    device = env.device
    root_pos = env.robot.data.root_pos_w.torch

    env._compute_goal_command()

    to_goal_w = env.goal_pos_w[:, :2] - root_pos[:, :2]
    goal_dist = torch.norm(to_goal_w, dim=-1).clamp_min(1.0e-6)

    prev_root_pos = env.last_robot_pos_w.clone()
    movement = root_pos[:, :2] - prev_root_pos[:, :2]
    progress = torch.sum(movement * env.command_dir_w, dim=-1)
    goal_dist_delta = env.prev_goal_dist - goal_dist

    env.last_robot_pos_w[:] = root_pos
    env.prev_goal_dist[:] = goal_dist
    env.progress_buf += progress

    n = root_pos.shape[0]
    zero = torch.zeros(n, device=device)

    local_y = root_pos[:, 1] - env.scene.env_origins[:, 1]
    out_of_road = torch.abs(local_y) > float(cfg.road_width) * 0.5
    raw_out_of_road = out_of_road
    if (
        bool(getattr(cfg, "multi_dynamic_ignore_out_of_road_reward", False))
        and bool(getattr(env, "multi_dynamic_enabled", False))
        and hasattr(env, "_multi_dynamic_scenario_mask")
    ):
        multi_mask_for_reward = env._multi_dynamic_scenario_mask()
        out_of_road = torch.where(
            multi_mask_for_reward,
            torch.zeros_like(out_of_road, dtype=torch.bool),
            out_of_road,
        )
    fall_down = root_pos[:, 2] < float(cfg.fall_height_threshold)
    reached_goal = goal_dist < float(cfg.reached_goal_radius)

    # ------------------------------------------------------------
    # Single-obstacle anchor for scenarios 1-8.
    # This avoids the Stage-B mixed policy forgetting the original one-obstacle
    # behaviors while still keeping the reward much lighter than the full reward.
    # ------------------------------------------------------------
    single_dist = torch.norm((env.obstacle_pos_w - root_pos)[:, :2], dim=-1)
    single_baseline = env.scenario_ids == 0
    single_considered = (~single_baseline) & env.obstacle_active

    single_radius = env.obstacle_radius_buf
    single_collision_distance = single_radius + float(cfg.robot_safe_radius) * 0.5
    single_collision = single_considered & (single_dist < single_collision_distance)

    single_safe_dist = single_radius + float(cfg.safety_margin) + float(cfg.robot_safe_radius) + 0.30
    single_proximity = torch.clamp(
        (single_safe_dist - single_dist) / single_safe_dist.clamp_min(1.0e-6),
        min=0.0,
        max=1.0,
    ) * single_considered.float()

    rel_single = env.obstacle_pos_w[:, :2] - root_pos[:, :2]
    goal_dir = env.command_dir_w
    goal_normal = torch.stack([-goal_dir[:, 1], goal_dir[:, 0]], dim=-1)
    single_along_goal = torch.sum(rel_single * goal_dir, dim=-1)
    single_lateral_goal = torch.abs(torch.sum(rel_single * goal_normal, dim=-1))
    single_path_relevant = (
        single_considered
        & (single_along_goal > -0.30)
        & (single_along_goal < goal_dist + 0.50)
        & (single_lateral_goal < float(getattr(cfg, "reward_stage_b_multi_path_corridor_width", 1.10)))
    )

    single_anchor = single_proximity * (
        1.0
        + float(getattr(cfg, "reward_stage_b_single_anchor_path_bonus", 0.50))
        * single_path_relevant.float()
    )

    # ------------------------------------------------------------
    # Multi-obstacle risk terms for scenarios 9/10.
    # Use all active obstacles for safety, but only the primary-risk obstacle
    # for front/rear directional shaping to avoid conflicting reward signals.
    # ------------------------------------------------------------
    use_multi_buffers = bool(getattr(env, "multi_dynamic_enabled", False)) and hasattr(env, "multi_obstacle_pos_w")

    multi_proximity = zero.clone()
    multi_front_penalty = zero.clone()
    multi_rear_reward = zero.clone()
    multi_collision = torch.zeros(n, dtype=torch.bool, device=device)
    multi_active_any = torch.zeros(n, dtype=torch.bool, device=device)

    if use_multi_buffers:
        active = env.multi_obstacle_active
        if hasattr(env, "_multi_dynamic_scenario_mask"):
            active = active & env._multi_dynamic_scenario_mask()[:, None]

        multi_active_any = active.any(dim=1)

        obs_pos = env.multi_obstacle_pos_w[:, :, :2]
        obs_vel = env.multi_obstacle_vel_w[:, :, :2]
        rel_obs_from_robot = obs_pos - root_pos[:, None, :2]
        rel_robot_from_obs = -rel_obs_from_robot

        dist_all = torch.norm(rel_obs_from_robot, dim=-1).clamp_min(1.0e-6)
        radius_all = env.multi_obstacle_radius_buf

        collision_dist_all = radius_all + float(cfg.robot_safe_radius) * 0.5
        multi_collision_each = active & (dist_all < collision_dist_all)
        multi_collision = multi_collision_each.any(dim=1)

        safe_dist_all = radius_all + float(cfg.safety_margin) + float(cfg.robot_safe_radius) + 0.30
        raw_danger = torch.clamp(
            (safe_dist_all - dist_all) / safe_dist_all.clamp_min(1.0e-6),
            min=0.0,
            max=1.0,
        )

        goal_dir_k = goal_dir[:, None, :]
        goal_normal_k = torch.stack([-goal_dir[:, 1], goal_dir[:, 0]], dim=-1)[:, None, :]

        along_goal = torch.sum(rel_obs_from_robot * goal_dir_k, dim=-1)
        lateral_goal = torch.abs(torch.sum(rel_obs_from_robot * goal_normal_k, dim=-1))

        path_relevant = (
            active
            & (along_goal > -0.30)
            & (
                along_goal
                < goal_dist[:, None]
                + float(getattr(cfg, "reward_stage_b_multi_path_after_goal_margin", 0.50))
            )
            & (
                lateral_goal
                < float(getattr(cfg, "reward_stage_b_multi_path_corridor_width", 1.10))
            )
        )

        risk_power = max(float(getattr(cfg, "reward_stage_b_multi_risk_power", 2.0)), 1.0)
        risk = torch.pow(raw_danger, risk_power) * path_relevant.float()

        huge_neg = torch.full_like(risk, -1.0e6)
        risk_for_argmax = torch.where(active, risk, huge_neg)
        primary_idx = torch.argmax(risk_for_argmax, dim=1)
        primary_risk = risk.gather(1, primary_idx.unsqueeze(1)).squeeze(1)
        multi_proximity = torch.max(risk, dim=1).values

        speed = torch.norm(obs_vel, dim=-1).clamp_min(1.0e-6)
        vel_dir = obs_vel / speed.unsqueeze(-1)
        signed_motion_side = torch.sum(rel_robot_from_obs * vel_dir, dim=-1)

        primary_signed_side = signed_motion_side.gather(1, primary_idx.unsqueeze(1)).squeeze(1)
        primary_speed = speed.gather(1, primary_idx.unsqueeze(1)).squeeze(1)
        primary_active = active.gather(1, primary_idx.unsqueeze(1)).squeeze(1)

        side_scale = max(float(getattr(cfg, "reward_stage_b_multi_side_scale", 0.40)), 1.0e-3)
        front_ratio = torch.sigmoid(primary_signed_side / side_scale)
        rear_ratio = torch.sigmoid(-primary_signed_side / side_scale)

        progress_gate = torch.clamp(goal_dist_delta / 0.02, min=0.0, max=1.0)
        speed_gate = (primary_speed > 0.05).float()
        primary_gate = primary_active.float() * speed_gate

        # Robot in the obstacle's forward side is dangerous; being behind the
        # primary obstacle is useful only if the robot is still making goal progress.
        multi_front_penalty = primary_gate * primary_risk * front_ratio
        multi_rear_reward = primary_gate * primary_risk * rear_ratio * progress_gate

    # For scenarios 9/10, use multi-obstacle collision/proximity.
    # For scenarios 1-8, use the regular single obstacle signal.
    collision = torch.where(multi_active_any, multi_collision, single_collision)
    base_proximity = torch.where(multi_active_any, multi_proximity, single_proximity)

    out_of_road_scale = float(getattr(cfg, "reward_stage_b_out_of_road_scale", 0.40))
    goal_delta_scale = float(getattr(cfg, "reward_stage_b_goal_delta_scale", 1.15))

    reward = (
        float(cfg.reward_progress_weight) * progress
        + float(cfg.reward_goal_distance_delta_weight) * goal_delta_scale * goal_dist_delta
        - float(cfg.reward_goal_distance_weight) * (goal_dist / max(float(cfg.goal_x), 1.0))
        - float(cfg.reward_time_penalty)
        - float(getattr(cfg, "reward_stage_b_multi_proximity_weight", 1.0))
        * float(cfg.reward_proximity_weight)
        * base_proximity
        - float(cfg.reward_collision_weight) * collision.float()
        - float(cfg.reward_out_of_road_weight) * out_of_road_scale * out_of_road.float()
        - float(cfg.reward_fall_weight) * fall_down.float()
        + float(cfg.reward_reached_goal_weight) * reached_goal.float()
        - float(getattr(cfg, "reward_stage_b_multi_front_penalty_weight", 0.80)) * multi_front_penalty
        + float(getattr(cfg, "reward_stage_b_multi_rear_reward_weight", 0.45)) * multi_rear_reward
        - float(getattr(cfg, "reward_stage_b_single_anchor_weight", 0.45)) * single_anchor
    )

    return reward
