"""ABS-style reach-avoid (RA) safety filter on HiSAF's 3x3 command interface (2026-09-03).

Port of Agile-But-Safe (He et al., RSS 2024) to the HiSAF pipeline, following the official
legged_gym/scripts/testbed.py (LeCAR-Lab/ABS):
  RA obs   = [body velocity (vx/2, vy/2, wz), goal polar (dist/goal_x, heading/pi), rays min-pooled to S sectors]
             (ABS: base lin/ang velocity, goal offset, 11 rays)
  g(s)     = +1 collision else -1 (HiSAF centre-distance collision rule), hindsight-softened over the H steps
             before a collision (1 - 2k/H at k steps before the crash)
  l(s)     = tanh(log2(d_goal / r_goal))  (<= 0 inside the goal radius)
  target   = gamma * max(g', min(l, V')) + (1-gamma) * max(l, g'),  V' = 1 at done, gamma = 0.999999
  net      = MLP (S+5) -> 64 -> 64 -> 1, tanh   (ABS: 19 -> 64 -> 64 -> 1, tanh)
  deploy   : recovery when V(s) > -eps (ABS: -twist_eps, 0.05). The recovery command is the cell of the 9
             whose commanded velocity, substituted for the velocity input, minimises V -- a discrete search
             over the command set replaces ABS's 10-step twist gradient descent; the frozen locomotion prior
             tracks the chosen command (the role of ABS's recovery policy).
All tensors follow the ray-observation layout of hisaf.baselines.ray_policy_env (obs dim 2198).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

RAY_N = 180
VEL_OFF = 12 * 180      # newest velocity frame [vx/2, vy/2, wz] (velocity history is newest-first)
GOAL_OFF = VEL_OFF + 36
OBS_DIM = GOAL_OFF + 2
VXY_SCALE = 2.0         # go2_avoidance_env._build_robot_velocity_observation: radar_bev_velocity_vxy_scale
GAMMA = 0.999999
REACH_TERMINAL_V = -0.5   # value of a goal-reaching terminal (inside the target set; episodes end on reach here,
                          # unlike ABS's env where the robot keeps producing l<=0 states after reaching)


def ra_obs_from_policy_obs(obs: torch.Tensor, sectors: int) -> torch.Tensor:
    """[N, S+5] from the 2198-D policy observation (newest ray frame, newest velocity, goal polar)."""
    n = obs.shape[0]
    rays = obs[:, :RAY_N].reshape(n, sectors, RAY_N // sectors).min(dim=-1).values
    return torch.cat([obs[:, VEL_OFF : VEL_OFF + 3], obs[:, GOAL_OFF : GOAL_OFF + 2], rays], dim=-1)


def reach_margin(goal_dist: torch.Tensor, r_goal: float) -> torch.Tensor:
    """ABS: l(s) = tanh(log2(d / r_goal)), non-positive once inside the goal radius."""
    return torch.tanh(torch.log2(goal_dist / r_goal + 1e-8))


class RAValueNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def hindsight_soften(g: torch.Tensor, done: torch.Tensor, collision: torch.Tensor, hindsight: int) -> torch.Tensor:
    """g, done, collision: [T, N] time-ordered (oldest first). Overwrite the H-1 steps before a collision-done
    with the ramp 1 - 2k/H (k = steps before the crash), restricted to the same episode (ABS hindsight)."""
    g_hs = g.clone()
    ep = torch.cumsum(torch.cat([torch.zeros_like(done[:1]), done[:-1]], dim=0).long(), dim=0)  # episode id per row
    crash = done & collision
    for k in range(1, hindsight):
        same_ep = ep[k:] == ep[:-k]
        m = crash[k:] & same_ep
        val = 1.0 - 2.0 * k / hindsight
        g_hs[:-k][m] = val
    return g_hs


def ra_bellman_target(v_next: torch.Tensor, done_next: torch.Tensor, g_next: torch.Tensor, l_now: torch.Tensor,
                      gamma: float = GAMMA, reach_next: torch.Tensor | None = None):
    """ABS discounted reach-avoid backup (testbed.py): V' = 1 at a failure/timeout terminal; V' = REACH_TERMINAL_V at a
    goal-reaching terminal (HiSAF terminates on reach, so the reached state itself never appears in the queue)."""
    v_next = torch.where(done_next, torch.ones_like(v_next), v_next)
    if reach_next is not None:
        v_next = torch.where(done_next & reach_next, torch.full_like(v_next, REACH_TERMINAL_V), v_next)
    return gamma * torch.maximum(g_next, torch.minimum(l_now, v_next)) + (1.0 - gamma) * torch.maximum(l_now, g_next)


class RAFilter:
    """Deployment-time filter: obs [N,2198] + agile logits [N,9] -> shielded logits [N,9]."""

    def __init__(self, path: str, raw_env, eps: float | None = None):
        ck = torch.load(path, map_location="cpu")
        self.raw_env = raw_env
        import os as _os
        self.road_guard = _os.environ.get("HISAF_RA_ROAD_GUARD", "1").strip() == "1"  # recovery restricted to in-road cells
        self.road_half = 0.5 * float(getattr(raw_env.cfg, "road_width", 4.0))
        self.road_margin, self.road_tau = 0.2, 1.0
        self.sectors = int(ck["sectors"])
        self.eps = float(ck.get("eps", 0.05) if eps is None else eps)
        self.dev = raw_env.device
        self.net = RAValueNet(self.sectors + 5, int(ck.get("hidden", 64))).to(self.dev)
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        vx = raw_env._get_vx_table().to(self.dev) / VXY_SCALE  # normalised command velocities
        vy = raw_env._get_vy_table().to(self.dev) / VXY_SCALE
        self.cand_vy_mps = raw_env._get_vy_table().to(self.dev).view(1, 3).expand(3, 3).reshape(9)  # m/s, for the road guard
        self.cand_v = torch.stack([vx.view(3, 1).expand(3, 3), vy.view(1, 3).expand(3, 3)], dim=-1).reshape(9, 2)
        self.cell_vx_id = torch.arange(9, device=self.dev) // 3
        self.cell_vy_id = torch.arange(9, device=self.dev) % 3
        self.n_steps = 0.0
        self.n_intervene = 0.0

    def _logits(self, cell: torch.Tensor) -> torch.Tensor:
        n = cell.shape[0]
        out = torch.zeros(n, 9, device=self.dev, dtype=torch.float32)
        ar = torch.arange(n, device=self.dev)
        out[ar, self.cell_vx_id[cell]] = 1.0
        out[ar, 3 + self.cell_vy_id[cell]] = 1.0
        out[:, 7] = 1.0
        return out

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        ra = ra_obs_from_policy_obs(obs.to(self.dev).float(), self.sectors)  # [N, S+5]
        v_now = self.net(ra)
        unsafe = v_now > -self.eps
        self.n_steps += float(ra.shape[0])
        self.n_intervene += float(unsafe.sum().item())
        if not bool(unsafe.any()):
            return actions
        n = ra.shape[0]
        cand = ra.unsqueeze(1).expand(n, 9, ra.shape[1]).clone()  # velocity input <- candidate command velocity
        cand[:, :, 0:2] = self.cand_v.unsqueeze(0)
        v_c = self.net(cand.reshape(n * 9, -1)).reshape(n, 9)
        if self.road_guard:  # road corridor = map knowledge (same as VO/APF): do not recover off the road
            y_local = self.raw_env.robot.data.root_pos_w.torch[:, 1] - self.raw_env.scene.env_origins[:, 1]
            y_ahead = y_local[:, None] + self.cand_vy_mps[None, :] * self.road_tau
            off_road = y_ahead.abs() > (self.road_half - self.road_margin)
            all_off = off_road.all(dim=1, keepdim=True)
            v_c = torch.where(off_road & ~all_off, torch.full_like(v_c, 2.0), v_c)
        best = v_c.argmin(dim=1)
        rec = self._logits(best).to(actions.dtype)
        return torch.where(unsafe.unsqueeze(-1), rec, actions)

    def intervention_rate(self) -> float:
        return float(self.n_intervene / max(self.n_steps, 1.0))
