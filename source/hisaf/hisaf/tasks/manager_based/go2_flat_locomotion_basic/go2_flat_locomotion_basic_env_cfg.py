from __future__ import annotations

from isaaclab.utils import configclass

# Isaac Lab 3.0 moved the velocity tasks to isaaclab_tasks.core.velocity (2.x: isaaclab_tasks.manager_based...).
# The 3.0 Go2 flat cfg defaults to the Newton (MJWarp) physics backend; HiSAF keeps PhysX because the
# frozen locomotion prior and every HiSAF avoidance task were trained/evaluated under PhysX.
from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg


def _set_base_velocity_command_range(
    cfg,
    *,
    lin_vel_x: tuple[float, float],
    lin_vel_y: tuple[float, float],
    ang_vel_z: tuple[float, float],
) -> None:
    """Set bidirectional velocity-command ranges while preserving official command visualization."""

    if not hasattr(cfg.commands, "base_velocity"):
        raise AttributeError("cfg.commands.base_velocity does not exist")

    base_velocity = cfg.commands.base_velocity
    base_velocity.debug_vis = True

    if not hasattr(base_velocity, "ranges"):
        raise AttributeError("cfg.commands.base_velocity.ranges does not exist")

    base_velocity.ranges.lin_vel_x = lin_vel_x
    base_velocity.ranges.lin_vel_y = lin_vel_y
    base_velocity.ranges.ang_vel_z = ang_vel_z


def _enable_self_collisions(cfg):
    robot=cfg.scene.robot; spawn=getattr(robot,"spawn",None)
    if spawn is None or getattr(spawn,"articulation_props",None) is None: return
    cfg.scene.robot=robot.replace(spawn=spawn.replace(
        articulation_props=spawn.articulation_props.replace(enabled_self_collisions=True)))


def _prefer_physx(cfg):
    """Select the Isaac Sim PhysX preset when the upstream cfg exposes a physics PresetCfg."""
    physics = getattr(getattr(cfg, "sim", None), "physics", None)
    physx = getattr(physics, "isaacsim_physx", None)
    if physics is not None and physx is not None and hasattr(physics, "default"):
        physics.default = physx


@configclass
class UnitreeGo2FlatEnvCfg_PLAY(UnitreeGo2FlatEnvCfg):
    """Play variant (the 2.x upstream class was removed in 3.0; same overrides as the old one)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class HiSAFGo2FlatLocomotionBasicEnvCfg(UnitreeGo2FlatEnvCfg):
    """HiSAF mirror of IsaacLab official Unitree Go2 flat velocity-locomotion task.

    This default class keeps the official Go2 Flat command distribution.
    Use the 1ms / 2ms / 3ms subclasses below for staged bidirectional speed training.
    """

    def __post_init__(self):
        super().__post_init__()
        _prefer_physx(self)
        _enable_self_collisions(self)

        if hasattr(self.commands, "base_velocity"):
            self.commands.base_velocity.debug_vis = True


@configclass
class HiSAFGo2FlatLocomotionBasicEnvCfg_PLAY(UnitreeGo2FlatEnvCfg_PLAY):
    """Play configuration for the HiSAF Go2 flat locomotion basic task."""

    def __post_init__(self):
        super().__post_init__()
        _prefer_physx(self)
        _enable_self_collisions(self)

        if hasattr(self.commands, "base_velocity"):
            self.commands.base_velocity.debug_vis = True


@configclass
class HiSAFGo2FlatLocomotionBasic1msEnvCfg(HiSAFGo2FlatLocomotionBasicEnvCfg):
    """Bidirectional 1m/s Go2 flat locomotion training task."""

    def __post_init__(self):
        super().__post_init__()
        _set_base_velocity_command_range(
            self,
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.6, 0.6),
            ang_vel_z=(-1.0, 1.0),
        )


@configclass
class HiSAFGo2FlatLocomotionBasic1msEnvCfg_PLAY(HiSAFGo2FlatLocomotionBasicEnvCfg_PLAY):
    """Bidirectional 1m/s Go2 flat locomotion play task."""

    def __post_init__(self):
        super().__post_init__()
        _set_base_velocity_command_range(
            self,
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.6, 0.6),
            ang_vel_z=(-1.0, 1.0),
        )


@configclass
class HiSAFGo2FlatLocomotionBasic2msEnvCfg(HiSAFGo2FlatLocomotionBasicEnvCfg):
    """Bidirectional 2m/s Go2 flat locomotion training task."""

    def __post_init__(self):
        super().__post_init__()
        _set_base_velocity_command_range(
            self,
            lin_vel_x=(-2.0, 2.0),
            lin_vel_y=(-0.8, 0.8),
            ang_vel_z=(-1.5, 1.5),
        )


@configclass
class HiSAFGo2FlatLocomotionBasic2msEnvCfg_PLAY(HiSAFGo2FlatLocomotionBasicEnvCfg_PLAY):
    """Bidirectional 2m/s Go2 flat locomotion play task."""

    def __post_init__(self):
        super().__post_init__()
        _set_base_velocity_command_range(
            self,
            lin_vel_x=(-2.0, 2.0),
            lin_vel_y=(-0.8, 0.8),
            ang_vel_z=(-1.5, 1.5),
        )


@configclass
class HiSAFGo2FlatLocomotionBasic3msEnvCfg(HiSAFGo2FlatLocomotionBasicEnvCfg):
    """Bidirectional 3m/s Go2 flat locomotion training task."""

    def __post_init__(self):
        super().__post_init__()
        _set_base_velocity_command_range(
            self,
            lin_vel_x=(-3.0, 3.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-2.0, 2.0),
        )


@configclass
class HiSAFGo2FlatLocomotionBasic3msEnvCfg_PLAY(HiSAFGo2FlatLocomotionBasicEnvCfg_PLAY):
    """Bidirectional 3m/s Go2 flat locomotion play task."""

    def __post_init__(self):
        super().__post_init__()
        _set_base_velocity_command_range(
            self,
            lin_vel_x=(-3.0, 3.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-2.0, 2.0),
        )
