"""Ray-observation training base for the retrained baselines (C2 REASAN-arch, ABS-style RA filter), 2026-09-03.

Everything is HiSAF's V8 pipeline (scenario mix, reward + RV3 overrides, PPO, 3x3 command interface,
frozen Go2 locomotion prior, goal-heading yaw); ONLY the perception input changes: instead of the LiDAR
float BEV + occupancy forecaster the policy sees the REASAN train-time ray geometry (3 rings x 180 azimuths,
single base-centred origin, body-yaw frame, min over rings) as a 12-frame history.

obs = [12 x 180 rays, newest first, same time offsets as the BEV history]  (2160)
    + [12 x 3 body-frame velocity history]                                 (36)   (base-class buffer)
    + [goal polar: distance/goal_x, heading/pi]                            (2)    (base-class waypoint obs)
    = 2198                                                                  (RAY_OBS)
No BEV-supervision tail (train with HISAF_BEV_SUP=0). HISAF_RAY_MAX_RANGE (default 4.0 m = the V8 BEV
window half-width) is the clip/normalisation range; REASAN itself used 3.0 m.
History bookkeeping reuses the base-class ring machinery: the ray frame is written to the same slot as
the velocity frame, and _update_radar_bev_history() is called with a zero BEV so that reset-pending
cold-start filling, the shared write index and the velocity history behave exactly as in V8.
"""

from __future__ import annotations

import copy
import os

import torch
from isaaclab.utils import configclass

from hisaf.reasan_compat.go2_avoidance_env_reasan_v2 import make_reasan_lidar_v2_cfg
from hisaf.sensor.multi_mesh_ray_caster_yaw_rotate import MultiMeshRayCasterYawRotate
from hisaf.tasks.direct.go2_avoidance.go2_avoidance_env import Go2AvoidanceEnv
from hisaf.tasks.direct.go2_avoidance.go2_avoidance_v8_env import (
    Go2AvoidanceV8OracleEnvCfg,
    Go2AvoidanceV8Scn16OracleEnvCfg,
    Go2AvoidanceV8Scn17OracleEnvCfg,
    Go2AvoidanceV8Scn18OracleEnvCfg,
    Go2AvoidanceV8Scn9MultiOracleEnvCfg,
    Go2AvoidanceV8Scn10MultiOracleEnvCfg,
)

RAY_N = 180
RAY_HIST = 12
VEL_HIST = 12
VEL_DIM = 3
GOAL_DIM = 2
RAY_OBS = RAY_HIST * RAY_N + VEL_HIST * VEL_DIM + GOAL_DIM  # 2198


class Go2AvoidanceRayEnv(Go2AvoidanceEnv):
    """HiSAF environment with a REASAN-geometry ray observation (no BEV, no forecaster)."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._ray_max_range = float(os.environ.get("HISAF_RAY_MAX_RANGE", "4.0"))
        self._ray_noise_std = float(os.environ.get("HISAF_RAY_NOISE_STD", "0.0"))  # eval-time corruption (parity: HISAF_V8_LIDAR_NOISE_STD)
        self._ray_dropout = float(os.environ.get("HISAF_RAY_DROPOUT", "0.0"))      # eval-time corruption (parity: HISAF_V8_LIDAR_DROPOUT)
        buf = int(self.radar_bev_history_buffer_size)
        self.ray_frame_buffer = torch.zeros(self.num_envs, buf, RAY_N, device=self.device)
        self._zero_bev = torch.zeros(self.num_envs, int(self.radar_bev_frame_buffer.shape[-1]), device=self.device)
        if not int(self.radar_bev_history_len) == RAY_HIST:
            raise RuntimeError(f"[HiSAF][RayEnv] expected history_len={RAY_HIST}, cfg gives {self.radar_bev_history_len}")
        if not bool(self.radar_bev_velocity_history_enabled) or not int(self.radar_bev_velocity_history_dim) == VEL_DIM:
            raise RuntimeError("[HiSAF][RayEnv] velocity history must be enabled with dim 3 (VelHist cfg chain)")
        if not int(self.cfg.observation_space) == RAY_OBS:
            raise RuntimeError(f"[HiSAF][RayEnv] cfg.observation_space={self.cfg.observation_space}, expected {RAY_OBS}")
        print(
            f"[HiSAF][RayEnv] obs={RAY_OBS} = {RAY_HIST}x{RAY_N} rays + {VEL_HIST}x{VEL_DIM} vel + {GOAL_DIM} goal"
            f" | ray range clip {self._ray_max_range:.1f} m | history interval {int(self.radar_bev_history_interval_steps)} steps"
            f" | noise_std={self._ray_noise_std} dropout={self._ray_dropout}"
        )

    def _setup_extra_sensors(self):
        # Isaac Lab 3.0: added before cloning via the base-class hook (base scene keeps the
        # unused world-fixed reasan_lidar).
        lcfg = copy.deepcopy(self.cfg.ray_lidar)
        if not bool(getattr(self.cfg, "distractor_enabled", False)):
            lcfg.mesh_prim_paths = [
                t for t in list(lcfg.mesh_prim_paths) if "Distractor" not in str(getattr(t, "prim_expr", t))
            ]
        self.ray_lidar = MultiMeshRayCasterYawRotate(lcfg)
        self.scene.sensors["ray_lidar"] = self.ray_lidar
        print(
            "[HiSAF][RayEnv] ray sensor created:",
            f"alignment={lcfg.ray_alignment}/rotate_dirs={lcfg.rotate_yaw_directions}",
            f"targets={[str(getattr(t, 'prim_expr', t)) for t in lcfg.mesh_prim_paths]}",
        )

    def _build_ray_frame(self) -> torch.Tensor:
        """[N,180] in [0,1]: min over the 3 rings of the distance from the root, clipped to the range."""
        r = self._ray_max_range
        hits = self.ray_lidar.data.ray_hits_w.torch
        d = torch.norm(hits - self.robot.data.root_pos_w.torch[:, None, :], dim=-1)
        if self._ray_noise_std > 0.0:
            d = d + torch.randn_like(d) * self._ray_noise_std
        if self._ray_dropout > 0.0:
            d = torch.where(torch.rand_like(d) < self._ray_dropout, torch.full_like(d, r), d)
        d = d.nan_to_num(nan=r, posinf=r, neginf=r).clip(min=0.0, max=r)
        return d.reshape(self.num_envs, 3, RAY_N).min(dim=1).values / r

    def _ray_history_flat(self) -> torch.Tensor:
        history_len = int(self.radar_bev_history_len)
        interval_steps = int(self.radar_bev_history_interval_steps)
        buffer_size = int(self.radar_bev_history_buffer_size)
        offsets = torch.arange(history_len, device=self.device, dtype=torch.long) * interval_steps
        read_indices = (int(self.radar_bev_write_index) - 1 - offsets) % buffer_size
        history = self.ray_frame_buffer[:, read_indices, :]
        return history.reshape(self.num_envs, history_len * RAY_N)

    def _get_observations(self) -> dict:
        rays = self._build_ray_frame()
        pending = self.radar_bev_history_reset_pending
        if torch.any(pending):  # cold start: fill the whole ring with the first valid frame (as the base does for BEV)
            self.ray_frame_buffer[pending, :, :] = rays[pending].unsqueeze(1)
        self.ray_frame_buffer[:, int(self.radar_bev_write_index), :] = rays
        # velocity history + pending flags + shared write index advance (BEV ring receives zeros, never read)
        self._update_radar_bev_history(self._zero_bev)
        obs = torch.cat(
            [self._ray_history_flat(), self._get_radar_bev_velocity_history_flat(), self._build_waypoint_observation()],
            dim=-1,
        )
        return {"policy": obs}


def make_reasan_lidar_v2_cfg_multi(count: int):
    """Fresh ray-sensor cfg for the multi-mover scenarios: the train-time REASAN geometry
    plus the extra movers that exist for this count (Obstacle1 when count>=2, Obstacle2
    when count>=3). Built via type(first_target) so no extra imports are needed."""
    cfg = make_reasan_lidar_v2_cfg()
    tgt_cls = type(cfg.mesh_prim_paths[0])
    extra = ["/World/envs/env_[^/]+/Obstacle1"] if count == 2 else ["/World/envs/env_[^/]+/Obstacle1", "/World/envs/env_[^/]+/Obstacle2"]
    cfg.mesh_prim_paths = list(cfg.mesh_prim_paths) + [
        tgt_cls(prim_expr=e, is_shared=False, merge_prim_meshes=True, track_mesh_transforms=True) for e in extra
    ]
    return cfg


# ---- task cfgs: V8 cfgs verbatim (scenarios, distractor band, reward knobs) + ray sensor + obs dim --------
@configclass
class Go2AvoidanceRayV8EnvCfg(Go2AvoidanceV8OracleEnvCfg):
    """Training task (scenario mix via HISAF_ENABLED_SCENARIOS, like the V8 training task)."""

    observation_space = RAY_OBS
    radar_bev_oracle_tail = False
    radar_bev_append_pose = False
    ray_lidar = make_reasan_lidar_v2_cfg()


@configclass
class Go2AvoidanceRayV8Scn9EnvCfg(Go2AvoidanceV8Scn9MultiOracleEnvCfg):
    """c2ray on scn9 (two movers): ray sensor sees Obstacle+Obstacle1."""
    observation_space = RAY_OBS
    radar_bev_oracle_tail = False
    radar_bev_append_pose = False
    ray_lidar = make_reasan_lidar_v2_cfg_multi(2)


@configclass
class Go2AvoidanceRayV8Scn10EnvCfg(Go2AvoidanceV8Scn10MultiOracleEnvCfg):
    """c2ray on scn10 (three movers): ray sensor sees Obstacle+Obstacle1+Obstacle2."""
    observation_space = RAY_OBS
    radar_bev_oracle_tail = False
    radar_bev_append_pose = False
    ray_lidar = make_reasan_lidar_v2_cfg_multi(3)


@configclass
class Go2AvoidanceRayV8Scn16EnvCfg(Go2AvoidanceV8Scn16OracleEnvCfg):
    observation_space = RAY_OBS
    radar_bev_oracle_tail = False
    radar_bev_append_pose = False
    ray_lidar = make_reasan_lidar_v2_cfg()


@configclass
class Go2AvoidanceRayV8Scn17EnvCfg(Go2AvoidanceV8Scn17OracleEnvCfg):
    observation_space = RAY_OBS
    radar_bev_oracle_tail = False
    radar_bev_append_pose = False
    ray_lidar = make_reasan_lidar_v2_cfg()


@configclass
class Go2AvoidanceRayV8Scn18EnvCfg(Go2AvoidanceV8Scn18OracleEnvCfg):
    observation_space = RAY_OBS
    radar_bev_oracle_tail = False
    radar_bev_append_pose = False
    ray_lidar = make_reasan_lidar_v2_cfg()
