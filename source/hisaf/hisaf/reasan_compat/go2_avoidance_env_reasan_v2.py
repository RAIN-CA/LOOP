"""REASAN baseline v2: V8 evaluation protocol + sensor-fidelity fixes (2026-09-02).

New subclass + new task ids; go2_avoidance_env_reasan.py and the old task id stay untouched
so the July numbers remain reproducible. Fixes, with the evidence that motivated each:
  P0-3 protocol : cfgs inherit the V8 Scn16/17/18 cfgs verbatim (distractor band |y| 2.1..3.3,
                  speed range, termination, success incl. out-of-road) and are run through
                  scripts/skrl/eval.py (HISAF_EVAL_POLICY=external) -> same counters/json as HiSAF.
  P0-4 ray frame: the stage-2 checkpoint was trained with rotate_yaw_directions=True
                  (REASAN_migrate .../filter_migrated_stage2/params/env.yaml): ray k is the BODY
                  azimuth -180+2k deg. The base-class reasan_lidar uses stock ray_alignment="yaw",
                  whose directions stay world-fixed (IsaacLab 2.3.2 ray_caster.py: "directions are
                  not rotated"). A second sensor built with MultiMeshRayCasterYawRotate is read instead.
  P0-2 targets  : Distractor.* prims are raycast targets (base reasan_lidar: Obstacle + ground only);
                  distractor poses are re-synced every step before the read (base env does the same).
  P1-2 lag      : the parent reads the lidar BEFORE _sync_obstacle_to_sim(), i.e. one step (20 ms)
                  behind the obstacle position used by _get_dones(); HiSAF reads after the sync.
                  v2 syncs first, then reads.
  P1-1 actuator : REASAN trained its filter with leg PD stiffness (0.9..1.1)*35 (go2_filter_env
                  __init__); HiSAF's Go2 cfg uses 25. HISAF_REASAN_KP (default 35, 0 = leave 25).
  P0-1 (11 ray centres) is deliberately NOT applied: training used num_ray_centers=1 and the actor
                  only ever consumed the first (base-centred) 3x180 block (_augment_ray_obs), so the
                  single-centre geometry IS the training distribution.
Env vars: HISAF_REASAN_CMD_SPEED (default 1.2; REASAN train range 0.5..2.0), HISAF_REASAN_KP (default 35).
"""

from __future__ import annotations

import copy
import os

import torch
from isaaclab.sensors import MultiMeshRayCasterCfg
from isaaclab.utils import configclass

from hisaf.reasan_compat.go2_avoidance_env_reasan import Go2AvoidanceEnvREASAN
from hisaf.reasan_compat.reasan_goal_command import DEFAULT_CMD_SPEED, compute_goal_directed_cmd_buffer
from hisaf.sensor.multi_mesh_ray_caster_yaw_rotate import MultiMeshRayCasterYawRotate, MultiMeshRayCasterYawRotateCfg
from hisaf.sensor.reasan_lidar_pattern import ReasanRay3x180PatternCfg
from hisaf.tasks.direct.go2_avoidance.go2_avoidance_v8_env import (
    Go2AvoidanceV8Scn16OracleEnvCfg,
    Go2AvoidanceV8Scn17OracleEnvCfg,
    Go2AvoidanceV8Scn18OracleEnvCfg,
)


def make_reasan_lidar_v2_cfg() -> MultiMeshRayCasterYawRotateCfg:
    """Fresh instance every call (never share/replace a cfg instance between task cfgs)."""
    return MultiMeshRayCasterYawRotateCfg(
        prim_path="/World/envs/env_[^/]+/Robot/base",
        update_period=0.0,  # recomputed lazily on each .data access (read once per step); never stale after reset
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),  # REASAN raycaster_measure: base, zero offset
        ray_alignment="yaw",
        rotate_yaw_directions=True,  # == REASAN attach_yaw_only_rotate=True (train-time sensor)
        pattern_cfg=ReasanRay3x180PatternCfg(),  # 3 rings x 180 az, z = 0/0.1/0.2 m, single centre (train-time)
        max_distance=6.0,
        debug_vis=False,
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_[^/]+/Obstacle", is_shared=False, merge_prim_meshes=True, track_mesh_transforms=True
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_[^/]+/Distractor[^/]*", is_shared=False, merge_prim_meshes=True, track_mesh_transforms=True
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/ground", is_shared=True, merge_prim_meshes=True, track_mesh_transforms=False
            ),
        ],
    )


class Go2AvoidanceEnvREASANv2(Go2AvoidanceEnvREASAN):
    """REASAN decision + locomotion on the V8 protocol, sensed through the train-time ray geometry."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._reasan_cmd_speed = float(os.environ.get("HISAF_REASAN_CMD_SPEED", str(DEFAULT_CMD_SPEED)))
        self._reasan_kp = float(os.environ.get("HISAF_REASAN_KP", "35"))
        if self._reasan_kp > 0.0:
            for act in self.robot.actuators.values():  # explicit DCMotor (UNITREE_GO2_CFG): gains live in these tensors
                act.stiffness[:] = self._reasan_kp
        print(
            f"[HiSAF][REASANv2] cmd_speed={self._reasan_cmd_speed:.2f} m/s | leg Kp={self._reasan_kp:g}"
            f" | sensor=reasan_lidar_v2 (yaw-rotated directions, targets incl. Distractor.*, read after obstacle sync)"
        )

    def _setup_extra_sensors(self):
        # Isaac Lab 3.0: added before cloning via the base-class hook (the base scene's
        # world-fixed reasan_lidar is kept but unused here).
        lcfg = copy.deepcopy(self.cfg.reasan_lidar_v2)
        if not bool(getattr(self.cfg, "distractor_enabled", False)):
            lcfg.mesh_prim_paths = [
                t for t in list(lcfg.mesh_prim_paths) if "Distractor" not in str(getattr(t, "prim_expr", t))
            ]
        self.reasan_lidar_v2 = MultiMeshRayCasterYawRotate(lcfg)
        self.scene.sensors["reasan_lidar_v2"] = self.reasan_lidar_v2
        print(
            "[HiSAF][REASANv2] sensor created:",
            f"alignment={lcfg.ray_alignment}/rotate_dirs={lcfg.rotate_yaw_directions}",
            f"max_range={lcfg.max_distance}",
            f"targets={[str(getattr(t, 'prim_expr', t)) for t in lcfg.mesh_prim_paths]}",
        )

    def _build_reasan_proprio_and_ray(self) -> tuple[torch.Tensor, torch.Tensor]:
        ang_vel_b = self.robot.data.root_com_ang_vel_b.torch * 0.25
        projected_gravity_b = self.robot.data.projected_gravity_b.torch
        self._reasan_cmd_buffer = compute_goal_directed_cmd_buffer(
            goal_pos_w=self.goal_pos_w,
            root_pos_w=self.robot.data.root_pos_w.torch,
            root_quat_w=self.robot.data.root_quat_w.torch,
            cmd_speed=float(getattr(self, "_reasan_cmd_speed", DEFAULT_CMD_SPEED)),
        )
        proprio = torch.cat([ang_vel_b, projected_gravity_b, self._reasan_cmd_buffer, self._reasan_high_actions], dim=-1)

        # identical to REASAN _augment_ray_obs(): distance from root, nan/inf -> 6, clip 6, min over 3 rings, clip 3, /3
        ray_hits_w = self.reasan_lidar_v2.data.ray_hits_w.torch
        ray_dists = torch.norm(ray_hits_w - self.robot.data.root_pos_w.torch[:, None, :], dim=-1)
        ray_dists = ray_dists.nan_to_num(nan=6.0, posinf=6.0, neginf=6.0).clip(min=0.0, max=6.0)
        actor_rays = ray_dists.reshape(self.num_envs, 3, 180).min(dim=1).values.clip(max=3.0) / 3.0
        return proprio, actor_rays

    def _pre_physics_step(self, actions: torch.Tensor):
        # actions (skrl / eval.py zeros) are ignored: the decision is REASAN's filter network.
        dt = float(self.cfg.sim.dt * self.cfg.decimation)
        self._update_dynamic_obstacles(dt)
        if bool(getattr(self.cfg, "distractor_enabled", False)) and hasattr(self, "distractors") and len(self.distractors) > 0:
            self._sync_distractors_to_sim(self._all_env_ids)
        self._sync_obstacle_to_sim()  # P1-2: sync BEFORE the lidar read (parent: after -> one-step lag)

        proprio, actor_rays = self._build_reasan_proprio_and_ray()
        self._reasan_high_actions = self._reasan_filter.act(proprio, actor_rays).clone()

        joint_pos_delta = self.robot.data.joint_pos.torch - self.robot.data.default_joint_pos.torch
        action_scaled = self._reasan_loco.step(
            high_level_cmd=self._reasan_high_actions,
            ang_vel_b=self.robot.data.root_com_ang_vel_b.torch,
            projected_gravity_b=self.robot.data.projected_gravity_b.torch,
            joint_pos_delta=joint_pos_delta,
            joint_vel=self.robot.data.joint_vel.torch,
            cmd_limits=self._reasan_filter.cmd_limits,
        )
        self._reasan_joint_pos_target = (action_scaled + self.robot.data.default_joint_pos.torch).clone()


# ---- task cfgs: V8 Scn cfgs verbatim + the v2 sensor (fresh instance per class) -------------------
@configclass
class Go2AvoidanceREASANv2Scn16EnvCfg(Go2AvoidanceV8Scn16OracleEnvCfg):
    reasan_lidar_v2 = make_reasan_lidar_v2_cfg()


@configclass
class Go2AvoidanceREASANv2Scn17EnvCfg(Go2AvoidanceV8Scn17OracleEnvCfg):
    reasan_lidar_v2 = make_reasan_lidar_v2_cfg()


@configclass
class Go2AvoidanceREASANv2Scn18EnvCfg(Go2AvoidanceV8Scn18OracleEnvCfg):
    reasan_lidar_v2 = make_reasan_lidar_v2_cfg()
