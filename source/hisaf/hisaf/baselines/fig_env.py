"""Figure-shoot env: Sync V8 env + official Isaac Lab velocity-arrow markers (2026-09-10).
Switch: HISAF_FIGURE_VEL_ARROWS=1 (off -> byte-identical behaviour to Go2AvoidanceV8SyncEnv)."""
import os
import torch
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from hisaf.baselines.sync_arrival import Go2AvoidanceV8SyncEnv


class Go2AvoidanceV8SyncCamEnv(Go2AvoidanceV8SyncEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._fig_arrows = os.environ.get("HISAF_FIGURE_VEL_ARROWS", "0").strip() == "1"
        self._fig_arrow_gain = float(os.environ.get("HISAF_FIGURE_ARROW_GAIN", "1.0"))
        if self._fig_arrows:
            self.set_debug_vis(True)
            print("[HiSAF][FigArrows] velocity arrow markers ENABLED (robot=green, obstacle=blue)")

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis and not hasattr(self, "_fig_robot_arrow"):
            rcfg = GREEN_ARROW_X_MARKER_CFG.copy(); rcfg.prim_path = "/Visuals/FigArrows/robot"
            ocfg = BLUE_ARROW_X_MARKER_CFG.copy(); ocfg.prim_path = "/Visuals/FigArrows/obstacle"
            for c in (rcfg, ocfg):
                c.markers["arrow"].scale = (0.5, 0.5, 0.5)
            ocfg.markers["arrow"].visual_material.diffuse_color = (0.45, 0.80, 0.45)  # medium light green
            self._fig_robot_arrow = VisualizationMarkers(rcfg)
            self._fig_obs_arrow = VisualizationMarkers(ocfg)
        if hasattr(self, "_fig_robot_arrow"):
            self._fig_robot_arrow.set_visibility(debug_vis)
            self._fig_obs_arrow.set_visibility(debug_vis)

    def _arrow(self, pos_w: torch.Tensor, vel_w: torch.Tensor, lift: float):
        xy = vel_w[:, :2]
        speed = torch.norm(xy, dim=1)
        heading = torch.atan2(xy[:, 1], xy[:, 0])
        zeros = torch.zeros_like(heading)
        quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading)
        scale = torch.ones(pos_w.shape[0], 3, device=pos_w.device)
        scale[:, 0] = torch.clamp(speed * self._fig_arrow_gain, min=0.15)
        trans = pos_w.clone(); trans[:, 2] += lift
        return trans, quat, scale

    def _debug_vis_callback(self, event):
        if not getattr(self, "_fig_arrows", False):
            return
        t, q, s = self._arrow(self.robot.data.root_pos_w.torch, self.robot.data.root_lin_vel_w.torch, 0.6)
        self._fig_robot_arrow.visualize(t, q, s)
        t, q, s = self._arrow(self.obstacle_pos_w, self.obstacle_vel_w, 1.2)
        self._fig_obs_arrow.visualize(t, q, s)
