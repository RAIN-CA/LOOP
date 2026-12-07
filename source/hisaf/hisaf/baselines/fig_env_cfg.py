"""Env cfg for the figure-shoot task (loaded lazily via string entry point, after the app launches)."""
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from hisaf.tasks.direct.go2_avoidance.go2_avoidance_v8_env import Go2AvoidanceV8Scn17OracleEnvCfg


@configclass
class Go2AvoidanceV8Scn17OracleCamEnvCfg(Go2AvoidanceV8Scn17OracleEnvCfg):
    """Scn17 OracleV8 + world-fixed oblique camera on the robot's right side (image left->right = +x)."""
    topdown_camera_enabled = True
    topdown_camera = CameraCfg(
        prim_path="/World/TopdownCamera", update_period=0.0, height=720, width=1080,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.1, 40.0)),
        offset=CameraCfg.OffsetCfg(pos=(4.0, -4.5, 3.2), rot=(-0.2126, 0.2126, 0.6744, 0.6744), convention="world"),
    )


from hisaf.tasks.direct.go2_avoidance.go2_avoidance_v8_env import Go2AvoidanceV8Scn16OracleEnvCfg


@configclass
class Go2AvoidanceV8Scn16OracleCamEnvCfg(Go2AvoidanceV8Scn16OracleEnvCfg):
    """Scn16 (in-distribution diagonal crosser) OracleV8 + the same oblique camera."""
    topdown_camera_enabled = True
    topdown_camera = CameraCfg(
        prim_path="/World/TopdownCamera", update_period=0.0, height=720, width=1080,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.1, 40.0)),
        offset=CameraCfg.OffsetCfg(pos=(4.0, -4.5, 3.2), rot=(-0.2126, 0.2126, 0.6744, 0.6744), convention="world"),
    )
