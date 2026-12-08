"""HiSAF V8 task family: LiDAR point-cloud float BEV over a robot-centred +-4 m window.

V8 = the V6.1 model (advection rollout decoder + R[9,K] risk head) on a new
perception front end and a slightly wider environment. Relative to the V6.1
training task (Go2AvoidanceVelHistoryDangerActiveStableOracleEnvCfg):

  1. Window  +-2.0 m -> +-4.0 m, grid kept at 32x32 (0.258 m node spacing),
     so obs stays 12*1024 + 36 + 2 + 3 + 5*1024 = 17449. The model reads the
     window from HISAF_BEV_XMIN/XMAX/YMIN/YMAX (train/eval scripts export +-4).
  2. C_t comes from a MultiMeshRayCaster LiDAR (360 azimuths x 3 rings at
     -3/0/+3 deg, yaw-levelled, 6 m range) via the deployable pipeline in
     hisaf.perception.v8_bev: z-band ground removal -> body frame -> node
     quantisation -> gaussian distance transform (sigma 0.35 m, 3-sigma cut).
     Same [0,1] float range as the V6.1 god-view gaussian, but painted from
     sensed surface points instead of privileged obstacle centres.
  3. Oracle targets T_k are rendered through the SAME sensor model: the exact
     forward-integrated future obstacle centres (_hisaf_oracle_future_centers,
     unchanged) are scanned analytically from the CURRENT pose (visibility +
     occlusion, physical radii) and rasterised by the same code path, so the
     advection decoder's persistence property (pred ~= C at init) survives.
  4. Road-shoulder distractor band |y| in [2.1, 2.3] -> [2.1, 3.3].

Godview variants (...V8Godview...) keep the new window/distractor band but use the
old analytic gaussian for C_t and T_k: the single-variable ablation for the
front-end change.

Nothing in go2_avoidance_env.py is modified; this module only subclasses it.
"""

from __future__ import annotations

import copy

from isaaclab.sensors import MultiMeshRayCaster, MultiMeshRayCasterCfg
from isaaclab.utils import configclass

import hisaf.learning.models.hisaf_model_v8  # noqa: F401  (registers v8_full / v8_noroll)
from hisaf.perception.v8_mixin import HisafV8PerceptionMixin
from hisaf.sensor.hisaf_lidar_pattern import HisafLidarPatternCfg

from .go2_avoidance_env import (
    Go2AvoidanceEnv,
    Go2AvoidanceVelHistoryDangerActiveStableOracleEnvCfg,
    Go2AvoidanceVelHistoryScn16DiagonalRandomOracleEnvCfg,
    Go2AvoidanceVelHistoryScn17HeadonRandomOracleEnvCfg,
    Go2AvoidanceVelHistoryScn18CurveRandomOracleEnvCfg,
    SCENARIO_DYNAMIC_OCCLUDED_DIAGONAL,
    SCENARIO_MULTI_DYNAMIC_CROSSING_2,
    SCENARIO_MULTI_DYNAMIC_CROSSING_3,
    SCENARIO_DYNAMIC_GATED_CROSSING,
)

V8_WINDOW_HALF = 4.0
V8_GRID = 32
V8_OBS = 17449
V8_DISTRACTOR_Y_ABS_MAX = 3.3
V8_LIDAR_AZIMUTHS = 360
V8_LIDAR_ELEVATIONS_DEG = (-3.0, 0.0, 3.0)
V8_LIDAR_MAX_RANGE = 6.0  # covers the window diagonal (4*sqrt(2) = 5.66 m)


def _v8_lidar_cfg() -> MultiMeshRayCasterCfg:
    """FRESH sensor cfg per task class. Never share one mutable cfg instance across
    task classes: a CameraCfg instance that was shared this way once left the camera
    silently un-created (0 frames captured), because the cfg objects are copied
    shallowly when the task configs are assembled.

    update_period=0.0: the sensor is lazily recomputed on every .data access and
    we access it exactly once per env step, so the frame is never stale after a
    reset (SensorBase.update only flags outdated-ness; period 0 keeps it always
    flagged, avoiding the float32 timestamp accumulation edge at period 0.02).
    """
    return MultiMeshRayCasterCfg(
        prim_path="/World/envs/env_[^/]+/Robot/base",
        update_period=0.0,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        ray_alignment="yaw",
        pattern_cfg=HisafLidarPatternCfg(num_azimuths=V8_LIDAR_AZIMUTHS, elevations_deg=V8_LIDAR_ELEVATIONS_DEG),
        max_distance=V8_LIDAR_MAX_RANGE,
        debug_vis=False,
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_[^/]+/Obstacle",
                is_shared=False,
                merge_prim_meshes=True,
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_[^/]+/Distractor[^/]*",
                is_shared=False,
                merge_prim_meshes=True,
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/ground",
                is_shared=True,
                merge_prim_meshes=True,
                track_mesh_transforms=False,
            ),
        ],
    )


def _v8_lidar_cfg_multi(count: int) -> MultiMeshRayCasterCfg:
    """Fresh sensor cfg for the multi-mover scenarios: _v8_lidar_cfg plus the extra movers
    that actually exist for this obstacle count (Obstacle1 when count>=2, Obstacle2 when
    count>=3). Listing a prim that is not created makes the ray caster raise by design."""
    cfg = _v8_lidar_cfg()
    extra = ["/World/envs/env_[^/]+/Obstacle1"] if count == 2 else ["/World/envs/env_[^/]+/Obstacle1", "/World/envs/env_[^/]+/Obstacle2"]
    cfg.mesh_prim_paths = list(cfg.mesh_prim_paths) + [
        MultiMeshRayCasterCfg.RaycastTargetCfg(
            prim_expr=e,
            is_shared=False,
            merge_prim_meshes=True,
            track_mesh_transforms=True,
        )
        for e in extra
    ]
    return cfg


# --------------------------------------------------------------------------- training task


@configclass
class Go2AvoidanceV8OracleEnvCfg(Go2AvoidanceVelHistoryDangerActiveStableOracleEnvCfg):
    """V8 training task: LiDAR float BEV, 32x32 over +-4 m, oracle tail (obs 17449)."""

    radar_bev_grid_size = V8_GRID
    radar_bev_x_min = -V8_WINDOW_HALF
    radar_bev_x_max = V8_WINDOW_HALF
    radar_bev_y_min = -V8_WINDOW_HALF
    radar_bev_y_max = V8_WINDOW_HALF
    observation_space = V8_OBS
    distractor_y_abs_max = V8_DISTRACTOR_Y_ABS_MAX
    # Base-class BEV paths are bypassed by the mixin; keep them switched to the
    # loud-failure setting in case anything reaches them by mistake.
    radar_bev_gaussian_enabled = False
    radar_bev_use_multimesh_raycaster = False
    radar_bev_fallback_to_scaffold = False
    # V8 perception knobs (read by HisafV8PerceptionMixin)
    v8_bev_source = "lidar"        # "lidar" | "godview"
    v8_oracle_render = "lidar"     # "lidar" | "godview"
    v8_lidar_z_min = 0.05          # accept hits with this height above ground (m) ...
    v8_lidar_z_max = 1.00          # ... up to this height (obstacle top is 0.7 m)
    v8_lidar_range_noise_std = 0.0  # along-ray gaussian noise (m); 0 = off
    v8_lidar_dropout_prob = 0.0     # per-ray dropout; 0 = off
    v8_scan_check_every = 0         # >0: periodic sensor-vs-analytic self-check print
    hisaf_lidar = _v8_lidar_cfg()


# --------------------------------------------------------------------------- eval tasks


@configclass
class Go2AvoidanceV8Scn16OracleEnvCfg(Go2AvoidanceVelHistoryScn16DiagonalRandomOracleEnvCfg):
    """Scn16 (diagonal, in-distribution) under V8 perception."""

    radar_bev_grid_size = V8_GRID
    radar_bev_x_min = -V8_WINDOW_HALF
    radar_bev_x_max = V8_WINDOW_HALF
    radar_bev_y_min = -V8_WINDOW_HALF
    radar_bev_y_max = V8_WINDOW_HALF
    observation_space = V8_OBS
    distractor_y_abs_max = V8_DISTRACTOR_Y_ABS_MAX
    radar_bev_gaussian_enabled = False
    radar_bev_use_multimesh_raycaster = False
    radar_bev_fallback_to_scaffold = False
    v8_bev_source = "lidar"
    v8_oracle_render = "lidar"
    v8_lidar_z_min = 0.05
    v8_lidar_z_max = 1.00
    v8_lidar_range_noise_std = 0.0
    v8_lidar_dropout_prob = 0.0
    v8_scan_check_every = 0
    hisaf_lidar = _v8_lidar_cfg()


@configclass
class Go2AvoidanceV8Scn19OccludedOracleEnvCfg(Go2AvoidanceV8Scn16OracleEnvCfg):
    """Scn19: occluded single-sided diagonal crosser under V8 perception (eval-only).
    Same collision-point math as scn16; mover enters from +y only, spawning outside a
    3-cylinder shoulder fence (HISAF_OCC_FENCE_Y<=0 disables; _X0/_DX set the span) so the
    approach is briefly visible, then hidden, then re-emerges close to the crossing."""
    force_scenario = SCENARIO_DYNAMIC_OCCLUDED_DIAGONAL
    dynamic_obstacle_min_speed = 1.6
    dynamic_obstacle_max_speed = 1.8
    diagonal_random_angle_min_deg = 5.0
    diagonal_random_angle_max_deg = 15.0
    scn_collision_radius = 0.25
    occluded_spawn_y_abs = 2.6


@configclass
class Go2AvoidanceV8Scn9MultiOracleEnvCfg(Go2AvoidanceV8Scn16OracleEnvCfg):
    """Scn9: TWO simultaneous edge-crossing movers under V8 lidar perception (eval-only).
    Extra movers Obstacle1 exists only here (count=2); the sensor gets a fresh cfg with
    the extra targets so the ray caster actually sees them."""
    force_scenario = SCENARIO_MULTI_DYNAMIC_CROSSING_2
    multi_dynamic_enabled = True
    multi_dynamic_obstacle_count = 2
    hisaf_lidar = _v8_lidar_cfg_multi(2)


@configclass
class Go2AvoidanceV8Scn10MultiOracleEnvCfg(Go2AvoidanceV8Scn16OracleEnvCfg):
    """Scn10: THREE simultaneous edge-crossing movers under V8 lidar perception."""
    force_scenario = SCENARIO_MULTI_DYNAMIC_CROSSING_3
    multi_dynamic_enabled = True
    multi_dynamic_obstacle_count = 3
    hisaf_lidar = _v8_lidar_cfg_multi(3)


@configclass
class Go2AvoidanceV8Scn20GatedOracleEnvCfg(Go2AvoidanceV8Scn16OracleEnvCfg):
    """Scn20: mirrored diagonal crosser through a two-post static gate at the collision
    point (eval-only). Narrow angle + small disc keep the mover's mouth-crossing inside
    the gate; posts via HISAF_GATE_X/HISAF_GATE_HALF (<=0 disables, C0 control)."""
    force_scenario = SCENARIO_DYNAMIC_GATED_CROSSING
    dynamic_obstacle_min_speed = 1.6
    dynamic_obstacle_max_speed = 1.8
    diagonal_random_angle_min_deg = 5.0
    diagonal_random_angle_max_deg = 15.0
    scn_collision_radius = 0.25


@configclass
class Go2AvoidanceV8Scn17OracleEnvCfg(Go2AvoidanceVelHistoryScn17HeadonRandomOracleEnvCfg):
    """Scn17 (head-on, motion-axis OOD) under V8 perception."""

    radar_bev_grid_size = V8_GRID
    radar_bev_x_min = -V8_WINDOW_HALF
    radar_bev_x_max = V8_WINDOW_HALF
    radar_bev_y_min = -V8_WINDOW_HALF
    radar_bev_y_max = V8_WINDOW_HALF
    observation_space = V8_OBS
    distractor_y_abs_max = V8_DISTRACTOR_Y_ABS_MAX
    radar_bev_gaussian_enabled = False
    radar_bev_use_multimesh_raycaster = False
    radar_bev_fallback_to_scaffold = False
    v8_bev_source = "lidar"
    v8_oracle_render = "lidar"
    v8_lidar_z_min = 0.05
    v8_lidar_z_max = 1.00
    v8_lidar_range_noise_std = 0.0
    v8_lidar_dropout_prob = 0.0
    v8_scan_check_every = 0
    hisaf_lidar = _v8_lidar_cfg()


@configclass
class Go2AvoidanceV8Scn18OracleEnvCfg(Go2AvoidanceVelHistoryScn18CurveRandomOracleEnvCfg):
    """Scn18 (curved crosser, dynamics OOD) under V8 perception."""

    radar_bev_grid_size = V8_GRID
    radar_bev_x_min = -V8_WINDOW_HALF
    radar_bev_x_max = V8_WINDOW_HALF
    radar_bev_y_min = -V8_WINDOW_HALF
    radar_bev_y_max = V8_WINDOW_HALF
    observation_space = V8_OBS
    distractor_y_abs_max = V8_DISTRACTOR_Y_ABS_MAX
    radar_bev_gaussian_enabled = False
    radar_bev_use_multimesh_raycaster = False
    radar_bev_fallback_to_scaffold = False
    v8_bev_source = "lidar"
    v8_oracle_render = "lidar"
    v8_lidar_z_min = 0.05
    v8_lidar_z_max = 1.00
    v8_lidar_range_noise_std = 0.0
    v8_lidar_dropout_prob = 0.0
    v8_scan_check_every = 0
    hisaf_lidar = _v8_lidar_cfg()


# --------------------------------------------------------------------------- godview ablation
# Same window / distractor band / obs, old analytic-gaussian C_t and T_k.


@configclass
class Go2AvoidanceV8GodviewOracleEnvCfg(Go2AvoidanceV8OracleEnvCfg):
    """V8-godview training task (front-end ablation)."""

    radar_bev_gaussian_enabled = True
    v8_bev_source = "godview"
    v8_oracle_render = "godview"
    hisaf_lidar = _v8_lidar_cfg()


@configclass
class Go2AvoidanceV8Scn16GodviewOracleEnvCfg(Go2AvoidanceV8Scn16OracleEnvCfg):
    radar_bev_gaussian_enabled = True
    v8_bev_source = "godview"
    v8_oracle_render = "godview"
    hisaf_lidar = _v8_lidar_cfg()


@configclass
class Go2AvoidanceV8Scn17GodviewOracleEnvCfg(Go2AvoidanceV8Scn17OracleEnvCfg):
    radar_bev_gaussian_enabled = True
    v8_bev_source = "godview"
    v8_oracle_render = "godview"
    hisaf_lidar = _v8_lidar_cfg()


@configclass
class Go2AvoidanceV8Scn18GodviewOracleEnvCfg(Go2AvoidanceV8Scn18OracleEnvCfg):
    radar_bev_gaussian_enabled = True
    v8_bev_source = "godview"
    v8_oracle_render = "godview"
    hisaf_lidar = _v8_lidar_cfg()


# --------------------------------------------------------------------------- env


class Go2AvoidanceV8Env(HisafV8PerceptionMixin, Go2AvoidanceEnv):
    """Go2AvoidanceEnv + V8 LiDAR sensor + V8 perception (mixin overrides the two BEV builders)."""

    cfg: Go2AvoidanceV8OracleEnvCfg

    def _setup_extra_sensors(self):
        # Called by the base _setup_scene after robot/obstacles/distractors/height_scanner/
        # reasan_lidar exist and BEFORE terrain + cloning (Isaac Lab 3.0: the sensor must be
        # queued before the ClonePlan is built; 2.x used to add it after clone_environments()).
        lcfg = copy.deepcopy(self.cfg.hisaf_lidar)
        if not bool(getattr(self.cfg, "distractor_enabled", False)):
            # Distractor prims only exist when enabled; raycasting a missing prim
            # raises at sensor init (same guard the base applies to height_scanner).
            lcfg.mesh_prim_paths = [
                t for t in list(lcfg.mesh_prim_paths)
                if "Distractor" not in str(getattr(t, "prim_expr", t))
            ]
        self.hisaf_lidar = MultiMeshRayCaster(lcfg)
        self.scene.sensors["hisaf_lidar"] = self.hisaf_lidar
        n_rays = int(lcfg.pattern_cfg.num_azimuths) * len(tuple(lcfg.pattern_cfg.elevations_deg))
        print(
            "[HiSAF][V8] LiDAR sensor created:",
            f"rays/env={n_rays}",
            f"azimuths={int(lcfg.pattern_cfg.num_azimuths)}",
            f"elevations_deg={tuple(lcfg.pattern_cfg.elevations_deg)}",
            f"alignment={lcfg.ray_alignment}",
            f"max_range={lcfg.max_distance}",
            f"targets={[str(getattr(t, 'prim_expr', t)) for t in lcfg.mesh_prim_paths]}",
            f"source={getattr(self.cfg, 'v8_bev_source', 'lidar')}",
            f"oracle_render={getattr(self.cfg, 'v8_oracle_render', 'lidar')}",
        )
