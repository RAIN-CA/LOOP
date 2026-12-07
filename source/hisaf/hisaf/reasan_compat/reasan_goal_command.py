"""把HiSAF环境的goal_pos_w转换成REASAN Filter网络训练时见过的cmd_buffer
格式,原样复刻go2_filter_env.py第1019-1035行generate_commands()的公式。

关键点(已用源码逐行确认,不是猜测):
    cmd_buffer[:2] = 本体坐标系下"朝向目标的单位方向向量" * 期望速度标量
    cmd_buffer[2]  = "当前朝向与期望朝向之间的误差角"(弧度,clip在±3.0),
                     不是角速度指令 —— 这是训练时的真实语义,如果误当成
                     wz角速度直接下达,是网络从未见过的错误输入格式。
    到达目标半径内(< 0.5m)时,cmd_buffer清零(停止指令)。

这次评估场景里,不需要像REASAN训练时那样偶尔随机重采样"期望朝向"/
"期望速度标量"(那是训练时为了让策略见过各种目标朝向组合而设计的随机化,
评估时目标点在整个episode内固定,不需要这层随机化) —— cmd_heading固定
为0(即"期望朝向"就是"正对目标点方向"本身,heading_error因此退化为
"当前机身朝向与目标方向之间的夹角"),cmd_speed固定为一个合理常数。
"""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils


DEFAULT_CMD_SPEED = 1.2  # m/s,期望速度标量,落在REASAN训练采样范围(0.5-2.0)中段
GOAL_REACHED_RADIUS = 0.5  # 与REASAN原版一致


def compute_goal_directed_cmd_buffer(
    goal_pos_w: torch.Tensor,      # (num_envs, 3) 世界坐标系目标位置
    root_pos_w: torch.Tensor,      # (num_envs, 3) 机器人当前位置
    root_quat_w: torch.Tensor,     # (num_envs, 4) 机器人当前姿态四元数(Isaac Lab 3.0: xyzw)
    cmd_speed: float = DEFAULT_CMD_SPEED,
) -> torch.Tensor:
    """返回(num_envs, 3)的cmd_buffer,格式与REASAN训练时generate_commands()
    产出的完全一致。"""
    device = root_pos_w.device
    num_envs = root_pos_w.shape[0]

    cmd_vel_dir = goal_pos_w[:, :2] - root_pos_w[:, :2]
    cmd_vel_dir = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(root_quat_w),
        torch.cat([cmd_vel_dir, torch.zeros((num_envs, 1), device=device)], dim=-1),
    )[:, :2]

    dist_to_goal = torch.norm(cmd_vel_dir, dim=-1)
    cmd_vel_dir = cmd_vel_dir / (dist_to_goal.unsqueeze(-1) + 1e-6)

    cmd_buffer = torch.zeros(num_envs, 3, device=device)
    cmd_buffer[:, :2] = cmd_vel_dir * cmd_speed

    # cmd_heading固定为0: "期望朝向"就是目标方向本身,heading_error退化为
    # 当前机身朝向和目标方向的夹角(atan2的结果本身已经是本体系下的角度,
    # 因为cmd_vel_dir已经旋转到本体坐标系,减去0不改变数值,这里保留减法
    # 是为了让公式结构和原版完全对应,不做隐式简化)
    cmd_heading = torch.zeros(num_envs, device=device)
    heading_error = math_utils.wrap_to_pi(
        torch.atan2(cmd_vel_dir[:, 1], cmd_vel_dir[:, 0]) - cmd_heading
    )
    cmd_buffer[:, 2] = heading_error.clip(min=-3.0, max=3.0)

    zero_mask = dist_to_goal < GOAL_REACHED_RADIUS
    cmd_buffer[zero_mask, :] = 0.0

    return cmd_buffer
