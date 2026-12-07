"""HiSAF Go2Avoidance环境的REASAN对比实验子类。

只新增文件,不修改go2_avoidance_env.py。通过继承覆盖4个方法,把"决策+执行"
这条完整链路换成REASAN自己的Filter网络+原始Locomotion,HiSAF只提供场景
生成/终止判定/评估协议(全部原样继承,不覆盖_get_dones/_reset_idx里的
场景逻辑)。

覆盖的方法:
    _get_observations  -> 跳过HiSAF自己的BEV构造,返回占位值(HiSAF自己的
                           skrl agent在这条路径下根本不会被调用,这个key
                           的实际内容无关紧要)
    _pre_physics_step   -> 用REASAN Filter网络的输出替代HiSAF自己的
                           _select_command_from_action()/_compute_goal_heading_wz(),
                           不做离散argmax/goal_heading覆盖
    _apply_action       -> 用REASAN原始Locomotion替代HiSAF自己的
                           locomotion_action_bridge
    _reset_idx          -> 在HiSAF原有reset逻辑之后,补充重置REASAN两个
                           模块的RNN隐藏状态

关键实现要点(均已用真实代码/实测确认,不是猜测):
    - REASAN水平LiDAR传感器self.reasan_lidar已在go2_avoidance_env.py里
      新增挂载(阶段一完成,已实测ray_hits_w shape=(N,540,3))
    - proprio拼接顺序: [ang_vel_b*0.25(3), projected_gravity_b(3),
      cmd_buffer(3,这里用"朝目标点前进"的简化指令代替REASAN自己的随机
      指令生成器), high_actions(3,即上一步Filter网络的输出,递归反馈)]
    - actor_ray: 3圈540条射线reshape(N,3,180).min(dim=1),clip(3.0)/3.0
    - joint_names在两边已实测确认完全一致(FL/FR/RL/RR_hip->thigh->calf),
      不需要任何重新映射
"""

from __future__ import annotations

import torch

from hisaf.tasks.direct.go2_avoidance.go2_avoidance_env import Go2AvoidanceEnv
from hisaf.reasan_compat.reasan_filter_model import ReasanFilterModel
from hisaf.reasan_compat.reasan_locomotion_adapter import ReasanLocomotionAdapter
from hisaf.reasan_compat.reasan_goal_command import compute_goal_directed_cmd_buffer


REASAN_FILTER_CHECKPOINT = (
    "/home/dion/workplace/REASAN_migrate/logs/rsl_rl/go2_lidar_migrate/"
    "filter_migrated_stage2/exported_for_hisaf.pt"
)
REASAN_LOCO_CHECKPOINT = (
    "/home/dion/workplace/REASAN/training/logs/rsl_rl/go2_lidar/loco_1/exported/policy.pt"
)


class Go2AvoidanceEnvREASAN(Go2AvoidanceEnv):
    """场景/终止判定/评估协议完全继承自HiSAF,决策+执行链路完全替换为REASAN。"""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._reasan_filter = ReasanFilterModel(
            checkpoint_path=REASAN_FILTER_CHECKPOINT,
            num_envs=self.num_envs,
            device=self.device,
        )
        self._reasan_loco = ReasanLocomotionAdapter(
            checkpoint_path=REASAN_LOCO_CHECKPOINT,
            num_envs=self.num_envs,
            num_joints=12,
            device=self.device,
            robot=self.robot,
        )
        # 上一步Filter网络的输出,作为下一步proprio的一部分递归反馈,
        # 对应REASAN self._high_actions的角色
        self._reasan_high_actions = torch.zeros(self.num_envs, 3, device=self.device)
        # 目标朝向指令(简化版Navigation),对应REASAN self._cmd_buffer的角色。
        # 当前先用"固定朝正前方"的占位实现,后续替换为真正的目标点朝向计算。
        self._reasan_cmd_buffer = torch.zeros(self.num_envs, 3, device=self.device)
        self._reasan_joint_pos_target = self.robot.data.default_joint_pos.torch.clone()

        # _get_dones()终止判定快照,详见_get_dones()覆盖方法的说明。
        # 已实测确认(episode_length_buf在terminated的同一step被清零到0):
        # DirectRLEnv.step()内部在计算完terminated/time_out之后、返回给
        # 调用方之前,会对本步终止的环境执行reset(官方文档确认的执行顺序)。
        # episode_length_buf只在IsaacLab基类DirectRLEnv内部被维护
        # (已确认go2_avoidance_env.py自己从未对它赋值,只读取),因此这个
        # 清零行为必然发生在基类内部,不是HiSAF自己代码的问题,也不能假设
        # HiSAF自己维护的其他属性"没在HiSAF代码里被清零"就是安全的。
        self._reasan_eval_last_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._reasan_eval_last_fall_down = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._reasan_eval_last_reached_goal = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._reasan_eval_last_time_out = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._reasan_eval_episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _get_observations(self) -> dict:
        # HiSAF自己的skrl agent在REASAN对比路径下不会被调用,这个返回值
        # 只是为了满足DirectRLEnv接口约定,内容无关紧要。用零张量占位,
        # 形状对齐HiSAF原本的observation_space,避免下游其他代码
        # (如有)按shape校验时出错。
        obs = torch.zeros(self.num_envs, self.cfg.observation_space, device=self.device)
        return {"policy": obs}

    def _build_reasan_proprio_and_ray(self) -> tuple[torch.Tensor, torch.Tensor]:
        """构造REASAN Filter网络需要的proprio(12维)和actor_ray(180维)。

        cmd_buffer这次改为每一步实时计算(不再是全零占位),复刻REASAN
        原版generate_commands()朝目标点导向的公式,目标点用HiSAF环境
        自己的self.goal_pos_w(在_reset_idx里由HiSAF场景逻辑设定,
        整个episode内固定,这次评估不需要再额外自己维护一个目标点)。
        """
        ang_vel_b = self.robot.data.root_com_ang_vel_b.torch * 0.25
        projected_gravity_b = self.robot.data.projected_gravity_b.torch

        self._reasan_cmd_buffer = compute_goal_directed_cmd_buffer(
            goal_pos_w=self.goal_pos_w,
            root_pos_w=self.robot.data.root_pos_w.torch,
            root_quat_w=self.robot.data.root_quat_w.torch,
        )

        proprio = torch.cat(
            [ang_vel_b, projected_gravity_b, self._reasan_cmd_buffer, self._reasan_high_actions],
            dim=-1,
        )

        ray_hits_w = self.reasan_lidar.data.ray_hits_w.torch
        ray_dists = torch.norm(ray_hits_w - self.robot.data.root_pos_w.torch[:, None, :], dim=-1)
        ray_dists = ray_dists.nan_to_num(nan=6.0, posinf=6.0, neginf=6.0).clip(min=0.0, max=6.0)
        actor_rays = ray_dists.reshape(self.num_envs, 3, 180).min(dim=1).values.clip(max=3.0) / 3.0

        return proprio, actor_rays

    def _pre_physics_step(self, actions: torch.Tensor):
        # actions参数来自DirectRLEnv标准流程(skrl agent的输出),这条路径下
        # 被完全忽略 —— 真正的决策由self._reasan_filter产生。
        #
        # 重要: 已用官方文档(isaaclab.envs.direct_rl_env)确认
        # _pre_physics_step()每个env step只调用一次,_apply_action()会被
        # 调用decimation(HiSAF配置=4)次。REASAN原版go2_filter_env.py里,
        # Filter/Locomotion两个LSTM的前向计算都只在(等价于)
        # _pre_physics_step()阶段算一次,_apply_action()只做廉价的平滑/
        # 缩放/写入。这里严格复刻这个结构,不把LSTM前向计算放进
        # _apply_action(),避免每个env step被重复调用4次。
        self._update_dynamic_obstacles(float(self.cfg.sim.dt * self.cfg.decimation))

        proprio, actor_rays = self._build_reasan_proprio_and_ray()
        # .clone(): act()被@torch.inference_mode()包裹,返回值是"推理张量",
        # 这个属性会传播给下游所有由它计算出的张量,导致后续任何原地修改
        # (比如_reset_idx里的清零)都会报错。在赋值源头clone()成普通张量,
        # 一次性切断传播,不需要给下游每一处操作都包inference_mode()。
        self._reasan_high_actions = self._reasan_filter.act(proprio, actor_rays).clone()

        joint_pos_delta = self.robot.data.joint_pos.torch - self.robot.data.default_joint_pos.torch
        joint_vel = self.robot.data.joint_vel.torch

        action_scaled = self._reasan_loco.step(
            high_level_cmd=self._reasan_high_actions,
            ang_vel_b=self.robot.data.root_com_ang_vel_b.torch,
            projected_gravity_b=self.robot.data.projected_gravity_b.torch,
            joint_pos_delta=joint_pos_delta,
            joint_vel=joint_vel,
            cmd_limits=self._reasan_filter.cmd_limits,
        )
        # 同上: action_scaled来自ReasanLocomotionAdapter.step()(同样被
        # inference_mode包裹),同样需要clone()切断推理张量属性传播。
        self._reasan_joint_pos_target = (action_scaled + self.robot.data.default_joint_pos.torch).clone()

        self._sync_obstacle_to_sim()

    def _apply_action(self):
        # 每个env step会被调用decimation次,这里只做廉价的重复写入
        # (幂等操作,不含任何LSTM前向计算),与REASAN原版结构一致。
        self.robot.actuators.target_command.set_position_index(value=self._reasan_joint_pos_target)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """覆盖此方法,在super()._get_dones()计算完终止判定的同一时刻,
        立刻把这一步的判定结果快照到self._reasan_eval_xxx,不使用HiSAF
        原生的self._last_xxx/self.episode_length_buf —— 这些会在
        本次step()返回之前、被IsaacLab基类的reset逻辑覆盖掉。
        """
        terminated, time_out = super()._get_dones()

        self._reasan_eval_last_collision = self._last_collision.clone()
        self._reasan_eval_last_fall_down = self._last_fall_down.clone()
        self._reasan_eval_last_reached_goal = self._last_reached_goal.clone()
        self._reasan_eval_last_time_out = self._last_time_out.clone()
        self._reasan_eval_episode_length_buf = self.episode_length_buf.clone()

        return terminated, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)

        if env_ids is None:
            env_ids = self._all_env_ids

        self._reasan_filter.reset(env_ids)
        self._reasan_loco.reset(env_ids)
        self._reasan_high_actions[env_ids] = 0.0
        self._reasan_cmd_buffer[env_ids] = 0.0
