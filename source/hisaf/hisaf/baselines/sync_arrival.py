"""Encounter-synchronised dynamic-obstacle protocol for speed sweeps (evaluation-only), 2026-09-05.

Problem: Scn16/17/18 back-solve the mover's spawn so that it passes the collision disc P=(4,0) after
T_obs = (spawn distance)/speed, counted from episode start. The robot reaches x=4 after T_rob ~ 2 s
regardless of the mover speed, so faster movers (1.9-3.2 m/s) pass P BEFORE the robot arrives and many
episodes contain no encounter at all -> success rises with obstacle speed (a protocol artefact, not skill).

Fix (this mixin, applied identically to every system): at reset, keep the base-class spawn geometry but
HIDE the mover (far away, inactive, spawn timer parked at 1e9 so the base never re-samples it) for
    hold = T_rob - T_obs - lead,  T_rob = (x_P - x_robot)/v_nom
seconds, then restore the stashed spawn state. The mover therefore reaches P when the robot does, at every
speed; at the standard speeds hold is ~0 s, i.e. the original protocol is recovered.
Env vars: HISAF_SYNC_V_NOM (nominal robot speed, default 1.9 m/s ~ 8 m / 4.2 s measured),
          HISAF_SYNC_LEAD (s, mover reaches P this long BEFORE the robot; default 0.0),
          HISAF_SYNC_MAX_HOLD (s, default 6.0), HISAF_SYNC_VERBOSE (1 = print per-reset statistics).
"""

from __future__ import annotations

import os

import torch

from hisaf.baselines.ray_policy_env import Go2AvoidanceRayEnv
from hisaf.reasan_compat.go2_avoidance_env_reasan_v2 import Go2AvoidanceEnvREASANv2
from hisaf.tasks.direct.go2_avoidance.go2_avoidance_v8_env import Go2AvoidanceV8Env


def time_to_closest_approach(pos: torch.Tensor, vel: torch.Tensor, kappa: torch.Tensor, target: torch.Tensor,
                             dt: float = 0.05, t_max: float = 6.0):
    """pos/vel [M,2] (local frame), kappa [M] (1/m, 0 = straight), target [2]. Returns (t*, d*) per mover.
    Straight movers: analytic closest approach. Curved movers: forward simulation with the env's update rule
    (rotate velocity by speed*kappa*dt, then integrate)."""
    m = pos.shape[0]
    rel = target.unsqueeze(0) - pos
    v2 = (vel * vel).sum(-1).clamp_min(1e-6)
    t_star = ((rel * vel).sum(-1) / v2).clamp(min=0.0, max=t_max)
    d_star = torch.norm(rel - vel * t_star.unsqueeze(-1), dim=-1)
    curved = kappa.abs() > 1e-6
    if bool(curved.any()):
        p, v, k = pos[curved].clone(), vel[curved].clone(), kappa[curved]
        best_d = torch.norm(target.unsqueeze(0) - p, dim=-1)
        best_t = torch.zeros_like(best_d)
        for i in range(int(round(t_max / dt))):
            spd = torch.norm(v, dim=-1).clamp_min(1e-6)
            dth = spd * k * dt
            cs, sn = torch.cos(dth), torch.sin(dth)
            v = torch.stack([cs * v[:, 0] - sn * v[:, 1], sn * v[:, 0] + cs * v[:, 1]], dim=-1)
            p = p + v * dt
            d = torch.norm(target.unsqueeze(0) - p, dim=-1)
            better = d < best_d
            best_d = torch.where(better, d, best_d)
            best_t = torch.where(better, torch.full_like(best_t, (i + 1) * dt), best_t)
        t_star = t_star.clone(); d_star = d_star.clone()
        t_star[curved] = best_t
        d_star[curved] = best_d
    return t_star, d_star


class SyncArrivalMixin:
    """Wraps _reset_idx / _update_dynamic_obstacles of a Go2Avoidance env (must precede the env in the MRO)."""

    def _sync_ensure(self):
        if getattr(self, "_sync_ready", False):
            return
        n, dev = self.num_envs, self.device
        self._sync_pending = torch.zeros(n, dtype=torch.bool, device=dev)
        self._sync_hold = torch.zeros(n, dtype=torch.long, device=dev)
        self._sync_pos = torch.zeros(n, 3, device=dev)
        self._sync_vel = torch.zeros(n, 3, device=dev)
        self._sync_curv = torch.zeros(n, device=dev)
        self._sync_ttl = torch.zeros(n, device=dev)
        self._sync_v_nom = float(os.environ.get("HISAF_SYNC_V_NOM", "1.9"))
        self._sync_lead = float(os.environ.get("HISAF_SYNC_LEAD", "0.0"))
        self._sync_ahead_min = float(os.environ.get("HISAF_SYNC_AHEAD_MIN", "0.0"))  # m short of P when the mover crosses
        self._sync_ahead_max = float(os.environ.get("HISAF_SYNC_AHEAD_MAX", "0.0"))
        self._sync_max_hold = float(os.environ.get("HISAF_SYNC_MAX_HOLD", "6.0"))
        self._sync_verbose = os.environ.get("HISAF_SYNC_VERBOSE", "0").strip() == "1"
        self._sync_stats = torch.zeros(3, device=dev)  # n_reset, n_held, sum_hold_s
        self._sync_ready = True
        print(f"[HiSAF][Sync] encounter-synchronised protocol: v_nom={self._sync_v_nom} lead={self._sync_lead}s"
              f" ahead=[{self._sync_ahead_min},{self._sync_ahead_max}]m max_hold={self._sync_max_hold}s")

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._sync_ensure()
        if env_ids is None:
            self._sync_pending[:] = False
        else:
            self._sync_pending[torch.as_tensor(env_ids, device=self.device).reshape(-1)] = False

    def _respawn_dynamic_obstacles(self, env_ids):
        """Base spawn first (geometry back-solved from the spawn point), then decide the hold from the CURRENT
        robot position and hide the mover until it is due. Scn16/17/18 are spawned by the first per-step
        _update_dynamic_obstacles() of an episode (spawn timer 0 at reset), so the hook must live here."""
        super()._respawn_dynamic_obstacles(env_ids)
        self._sync_ensure()
        ids = torch.as_tensor(env_ids, device=self.device).reshape(-1)
        if ids.numel() == 0:
            return
        self._sync_stats[0] += float(ids.numel())
        act = self.obstacle_active[ids] & (torch.norm(self.obstacle_vel_w[ids, :2], dim=-1) > 1e-4)
        ids = ids[act]
        if ids.numel() == 0:
            return
        origins = self.scene.env_origins[ids, :2]
        pos_l = self.obstacle_pos_w[ids, :2] - origins
        cx = float(getattr(self.cfg, "scn_collision_center_x", 4.0))
        cy = float(getattr(self.cfg, "scn_collision_center_y", 0.0))
        target = torch.tensor([cx, cy], device=self.device)
        t_obs, _ = time_to_closest_approach(pos_l, self.obstacle_vel_w[ids, :2], self.obstacle_curvature[ids], target)
        robot_x = self.robot.data.root_pos_w.torch[ids, 0] - origins[:, 0]
        d_ahead = self._sync_ahead_min + torch.rand(ids.numel(), device=self.device) * (self._sync_ahead_max - self._sync_ahead_min)
        t_rob = ((cx - d_ahead - robot_x) / self._sync_v_nom).clamp(min=0.0)  # robot d_ahead short of P when the mover crosses
        dt = float(self.cfg.sim.dt * self.cfg.decimation)
        hold_s = (t_rob - t_obs - self._sync_lead).clamp(min=0.0, max=self._sync_max_hold)
        hold_steps = torch.round(hold_s / dt).long()
        held = hold_steps >= 1
        if bool(held.any()):
            h = ids[held]
            self._sync_pos[h] = self.obstacle_pos_w[h]
            self._sync_vel[h] = self.obstacle_vel_w[h]
            self._sync_curv[h] = self.obstacle_curvature[h]
            self._sync_ttl[h] = self.obstacle_curve_ttl[h]
            self._sync_hold[h] = hold_steps[held]
            self._sync_pending[h] = True
            self._set_obstacle_far_away(h)          # hidden + inactive until due
            self.obstacle_spawn_timer[h] = 1.0e9    # base never re-samples it (single-pass semantics)
            self._sync_stats[1] += float(h.numel())
            self._sync_stats[2] += float(hold_s[held].sum().item())
        if self._sync_verbose and int(self._sync_stats[0].item()) % 2048 < ids.numel():
            n0, n1, s = self._sync_stats.tolist()
            print(f"[HiSAF][Sync] spawns={int(n0)} held={int(n1)} ({100.0*n1/max(n0,1):.1f}%) mean_hold={s/max(n1,1):.2f}s")

    def _update_dynamic_obstacles(self, dt: float):
        if getattr(self, "_sync_ready", False) and bool(self._sync_pending.any()):
            self._sync_hold[self._sync_pending] -= 1
            rel = self._sync_pending & (self._sync_hold <= 0)
            if bool(rel.any()):
                self.obstacle_pos_w[rel] = self._sync_pos[rel]
                self.obstacle_vel_w[rel] = self._sync_vel[rel]
                self.obstacle_curvature[rel] = self._sync_curv[rel]
                self.obstacle_curve_ttl[rel] = self._sync_ttl[rel]
                self.obstacle_active[rel] = True
                self._sync_pending[rel] = False
        super()._update_dynamic_obstacles(dt)

    def sync_stats(self) -> dict:
        if not getattr(self, "_sync_ready", False):
            return {}
        n0, n1, s = self._sync_stats.tolist()
        return {"resets": int(n0), "held": int(n1), "held_frac": n1 / max(n0, 1.0), "mean_hold_s": s / max(n1, 1.0)}


class Go2AvoidanceV8SyncEnv(SyncArrivalMixin, Go2AvoidanceV8Env):
    pass


class Go2AvoidanceRaySyncEnv(SyncArrivalMixin, Go2AvoidanceRayEnv):
    pass


class Go2AvoidanceREASANv2SyncEnv(SyncArrivalMixin, Go2AvoidanceEnvREASANv2):
    pass
