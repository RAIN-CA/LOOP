"""Privileged classical baselines on HiSAF's 3x3 command interface (pure torch, eval-only, 2026-09-02).

make_policy(name, raw_env) -> callable(obs) -> logits [N, 9]   (scripts/skrl/eval.py, HISAF_EVAL_POLICY=apf|vo)

Both read GROUND-TRUTH obstacle state from the env (privileged: true positions and velocities of the mover,
the static distractors and the goal), then commit to ONE of the same 9 discrete cells HiSAF uses:
vx in {-vmax, 0, +vmax} x vy in {-vy_max, 0, +vy_max} (values read from the env tables). Yaw is the same
goal-heading controller HiSAF is evaluated with (wz_id=1; ignored under HISAF_YAW_CONTROL_MODE=goal_heading),
so body +x points at the goal and the cells are expressed in that body frame.

APF  (Khatib): attractive unit force to the goal + repulsive forces from every obstacle/distractor inside
     influence radius rho0 (optionally on the obstacle position extrapolated t_ahead seconds) plus a tangential
     (vortex) term that breaks the head-on symmetry deadlock, plus road-edge repulsion; the resultant DIRECTION
     is snapped to the angularly nearest non-stop cell.
VO   (velocity obstacles, sampling form): each cell is tested against every obstacle with the true relative
     velocity; a cell is admissible if no collision (combined radius + margin) occurs within horizon tau and
     it keeps the robot inside the road; the admissible cell closest to the preferred velocity (vmax toward
     the goal) wins; if none is admissible the cell with the largest time-to-collision wins. RVO is not used:
     the mover is a non-reactive kinematic body, so the reciprocal assumption does not hold.
Env vars: HISAF_APF_RHO0 (2.0 m) HISAF_APF_KREP (2.0) HISAF_APF_KTAN (0.5) HISAF_APF_TAHEAD (0.25 s) HISAF_APF_ROAD_RHO (0.6 m)
          HISAF_VO_TAU (2.0 s) HISAF_VO_MARGIN (0.10 m) HISAF_VO_ROAD_TAU (1.0 s) HISAF_VO_ROAD_MARGIN (0.20 m)
"""

from __future__ import annotations

import math
import os

import torch


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)) or default)


def _yaw_from_quat_xyzw(q: torch.Tensor) -> torch.Tensor:
    # Isaac Lab 3.0 quaternion order is (x, y, z, w).
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class _Common:
    def __init__(self, env):
        self.env = env
        self.dev = env.device
        cfg = env.cfg
        self.vx_tab = env._get_vx_table().to(self.dev)  # [-vmax, 0, vmax]
        self.vy_tab = env._get_vy_table().to(self.dev)  # [-vy, 0, vy]
        self.vmax = float(self.vx_tab[2].item())
        self.r_robot = float(getattr(cfg, "robot_collision_radius", 0.30))
        self.r_obs = float(getattr(cfg, "obstacle_physical_radius", 0.35)) + self.r_robot  # centre-distance rule
        self.r_dis = float(getattr(cfg, "distractor_radius", 0.30)) + self.r_robot
        self.road_half = 0.5 * float(getattr(cfg, "road_width", 4.0))
        # 9 cells in body frame, index = 3*vx_id + vy_id  (vx_id, vy_id in 0..2)
        vx = self.vx_tab.view(3, 1).expand(3, 3)
        vy = self.vy_tab.view(1, 3).expand(3, 3)
        self.cells_b = torch.stack([vx, vy], dim=-1).reshape(9, 2)  # [9, 2]
        self.cell_vx_id = torch.arange(9, device=self.dev) // 3
        self.cell_vy_id = torch.arange(9, device=self.dev) % 3

    def state(self):
        e = self.env
        p = e.robot.data.root_pos_w.torch[:, :2]
        yaw = _yaw_from_quat_xyzw(e.robot.data.root_quat_w.torch)
        g = e.goal_pos_w[:, :2]
        pos = [e.obstacle_pos_w[:, None, :2]]
        vel = [e.obstacle_vel_w[:, None, :2]]
        act = [e.obstacle_active[:, None]]
        rad = [torch.full_like(e.obstacle_active[:, None], self.r_obs, dtype=torch.float32)]
        if bool(getattr(e, "multi_dynamic_enabled", False)):
            pos.append(e.multi_obstacle_pos_w[:, :, :2])
            vel.append(e.multi_obstacle_vel_w[:, :, :2])
            act.append(e.multi_obstacle_active)
            rad.append(torch.full_like(e.multi_obstacle_active, self.r_obs, dtype=torch.float32))
        if bool(getattr(e.cfg, "distractor_enabled", False)):
            pos.append(e.distractor_pos_w[:, :, :2])
            vel.append(torch.zeros_like(e.distractor_pos_w[:, :, :2]))
            act.append(e.distractor_active)
            rad.append(torch.full_like(e.distractor_active, self.r_dis, dtype=torch.float32))
        O, V, A, R = torch.cat(pos, 1), torch.cat(vel, 1), torch.cat(act, 1), torch.cat(rad, 1)
        A = A & (torch.norm(O - p[:, None, :], dim=-1) < 10.0)  # parked/far bodies are irrelevant
        y_local = p[:, 1] - e.scene.env_origins[:, 1]
        return p, yaw, g, O, V, A, R, y_local

    def logits(self, cell: torch.Tensor) -> torch.Tensor:
        n = cell.shape[0]
        out = torch.zeros(n, 9, device=self.dev, dtype=torch.float32)
        ar = torch.arange(n, device=self.dev)
        out[ar, self.cell_vx_id[cell]] = 1.0
        out[ar, 3 + self.cell_vy_id[cell]] = 1.0
        out[:, 7] = 1.0  # wz zero (ignored under goal_heading yaw)
        return out

    @staticmethod
    def to_body(v_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(yaw), torch.sin(yaw)
        return torch.stack([c * v_w[:, 0] + s * v_w[:, 1], -s * v_w[:, 0] + c * v_w[:, 1]], dim=-1)

    @staticmethod
    def to_world(v_b: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:  # v_b [N,K,2], yaw [N]
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        return torch.stack([c * v_b[..., 0] - s * v_b[..., 1], s * v_b[..., 0] + c * v_b[..., 1]], dim=-1)


class APFPolicy(_Common):
    def __init__(self, env):
        super().__init__(env)
        self.rho0, self.k_rep = _f("HISAF_APF_RHO0", 2.0), _f("HISAF_APF_KREP", 2.0)
        self.t_ahead, self.road_rho = _f("HISAF_APF_TAHEAD", 0.25), _f("HISAF_APF_ROAD_RHO", 0.6)
        self.k_tan = _f("HISAF_APF_KTAN", 0.5)  # tangential (vortex) term: breaks the head-on symmetry deadlock
        nz = torch.norm(self.cells_b, dim=-1) > 1e-6
        self.dir_cells = torch.nonzero(nz).flatten()  # the 8 non-stop cells
        self.dir_unit = self.cells_b[self.dir_cells] / torch.norm(self.cells_b[self.dir_cells], dim=-1, keepdim=True)
        print(f"[HiSAF][APF] rho0={self.rho0} k_rep={self.k_rep} k_tan={self.k_tan} t_ahead={self.t_ahead} road_rho={self.road_rho}")

    def __call__(self, obs=None) -> torch.Tensor:
        p, yaw, g, O, V, A, R, y_local = self.state()
        to_goal = g - p
        f_att = to_goal / (torch.norm(to_goal, dim=-1, keepdim=True) + 1e-6)
        rel = p[:, None, :] - (O + V * self.t_ahead)  # [N,M,2] robot minus obstacle
        cdist = torch.norm(rel, dim=-1)
        d = (cdist - R).clamp(min=1e-3)  # surface distance under the centre-distance collision rule
        gain = torch.where(A & (d < self.rho0), self.k_rep * (1.0 / d - 1.0 / self.rho0) / (d * d), torch.zeros_like(d))
        rel_u = rel / (cdist[..., None] + 1e-6)
        f_rep = (gain[..., None] * rel_u).sum(dim=1)
        # tangential term: slide around the obstacle on the side the robot already is (fallback: toward road centre)
        side = torch.sign(rel[..., 1])
        side = torch.where(side.abs() < 0.5, -torch.sign(y_local)[:, None] + (y_local.abs() < 1e-6).float()[:, None], side)
        perp = torch.stack([-rel_u[..., 1], rel_u[..., 0]], dim=-1)  # +90 deg of rel_u
        perp = perp * torch.sign(perp[..., 1] * side + 1e-9)[..., None]  # flip so that perp points to the chosen side
        f_rep = f_rep + (self.k_tan * gain[..., None] * perp).sum(dim=1)
        # road edges: repel toward the centre line when closer than road_rho to either edge
        de = (self.road_half - y_local).clamp(min=1e-3)  # to left edge (+y)
        dr = (self.road_half + y_local).clamp(min=1e-3)  # to right edge (-y)
        f_road_y = -torch.where(de < self.road_rho, (1.0 / de - 1.0 / self.road_rho) / (de * de), torch.zeros_like(de))
        f_road_y = f_road_y + torch.where(dr < self.road_rho, (1.0 / dr - 1.0 / self.road_rho) / (dr * dr), torch.zeros_like(dr))
        f = f_att + f_rep
        f[:, 1] = f[:, 1] + f_road_y
        f_b = self.to_body(f, yaw)
        fn = torch.norm(f_b, dim=-1, keepdim=True)
        f_b = torch.where(fn > 1e-6, f_b / (fn + 1e-9), torch.tensor([[1.0, 0.0]], device=self.dev))
        cos = f_b @ self.dir_unit.t()  # [N,8]
        cell = self.dir_cells[cos.argmax(dim=1)]
        return self.logits(cell)


class VOPolicy(_Common):
    def __init__(self, env):
        super().__init__(env)
        self.tau, self.margin = _f("HISAF_VO_TAU", 2.0), _f("HISAF_VO_MARGIN", 0.10)
        self.road_tau, self.road_margin = _f("HISAF_VO_ROAD_TAU", 1.0), _f("HISAF_VO_ROAD_MARGIN", 0.20)
        print(f"[HiSAF][VO] tau={self.tau} margin={self.margin} road_tau={self.road_tau} road_margin={self.road_margin}")

    def __call__(self, obs=None) -> torch.Tensor:
        p, yaw, g, O, V, A, R, y_local = self.state()
        n = p.shape[0]
        cw = self.to_world(self.cells_b[None].expand(n, 9, 2), yaw)  # [N,9,2] candidate velocities (world)
        v_rel = cw[:, :, None, :] - V[:, None, :, :]  # [N,9,M,2]
        r = (O - p[:, None, :])[:, None, :, :]  # [N,1,M,2]
        rr = (R + self.margin)[:, None, :]  # [N,1,M]
        a = (v_rel * v_rel).sum(-1)
        b = -2.0 * (r * v_rel).sum(-1)
        c = (r * r).sum(-1) - rr * rr
        disc = b * b - 4.0 * a * c
        t1 = (-b - torch.sqrt(disc.clamp(min=0.0))) / (2.0 * a + 1e-9)
        inside = c <= 0.0
        hit = A[:, None, :] & ((disc >= 0.0) & (t1 >= 0.0) & (t1 <= self.tau) | inside)
        ttc = torch.where(hit, torch.where(inside, torch.zeros_like(t1), t1), torch.full_like(t1, float("inf")))
        ttc_min = ttc.min(dim=2).values  # [N,9]
        y_ahead = y_local[:, None] + cw[:, :, 1] * self.road_tau
        road_ok = y_ahead.abs() <= (self.road_half - self.road_margin)
        v_pref = self.vmax * (g - p) / (torch.norm(g - p, dim=-1, keepdim=True) + 1e-6)
        cost = torch.norm(cw - v_pref[:, None, :], dim=-1)  # [N,9]
        admissible = torch.isinf(ttc_min) & road_ok
        any_ok = admissible.any(dim=1)
        best_ok = torch.where(admissible, cost, torch.full_like(cost, float("inf"))).argmin(dim=1)
        fallback = (torch.where(road_ok, ttc_min, ttc_min.clamp(max=self.tau) - 100.0) - 1e-3 * cost).argmax(dim=1)
        cell = torch.where(any_ok, best_ok, fallback)
        return self.logits(cell)


def make_policy(name: str, raw_env):
    name = str(name).strip().lower()
    if name == "apf":
        return APFPolicy(raw_env)
    if name == "vo":
        return VOPolicy(raw_env)
    raise ValueError(f"unknown HISAF_EVAL_POLICY={name} (expected model|external|noadapter|apf|vo)")
