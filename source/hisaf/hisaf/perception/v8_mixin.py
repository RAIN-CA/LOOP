"""HiSAF V8 perception mixin (pure torch; IsaacLab-free so it is unit-testable).

Mixed into Go2AvoidanceV8Env (go2_avoidance_v8_env.py). It overrides two base
methods of Go2AvoidanceEnv:

    _build_radar_bev_observation   C_t  <- LiDAR point cloud (or god-view gaussian)
    _build_oracle_future_maps      T_k  <- analytic LiDAR-view render of the exact
                                           forward-integrated future obstacle
                                           centres, from the CURRENT robot pose

and relies on these base attributes/methods (all present in go2_avoidance_env.py):
    self.cfg, self.num_envs, self.device, self.robot.data.root_pos_w/root_quat_w (.torch),
    self.scene.env_origins, self.radar_bev_obs, self.episode_length_buf,
    self._get_yaw_from_quat_xyzw, self._gather_obstacle_centers_b,
    self._hisaf_oracle_future_centers, self._build_radar_bev_gaussian_observation,
    self.hisaf_lidar (MultiMeshRayCaster created in _setup_scene).

Column order contract (primary obstacle, multi obstacles..., distractors...) is
shared by _gather_obstacle_centers_b and _hisaf_oracle_future_centers; the
radius vector built here follows the same order and asserts the length.

Env switches (all optional):
    HISAF_V8_SCAN_CHECK=<N>   every N env steps print sensor-vs-analytic C_t agreement
    HISAF_V8_DUMP_DIR=<dir>   save npz frames (sensor C_t, analytic C_t, T_1..T_K,
                              raw points, centres) for rendering / figures
    HISAF_V8_DUMP_EVERY=<N>   dump period in env steps (default 25)
    HISAF_V8_DUMP_N=<M>       envs per dump (default 4)
    HISAF_V8_DUMP_MAX=<M>     stop after M dumps (default 40)
    HISAF_V8_LIDAR_NOISE_STD / HISAF_V8_LIDAR_DROPOUT  override the cfg noise knobs
"""

from __future__ import annotations

import os
import time

import torch

from .v8_bev import (
    V8BevGrid,
    analytic_cylinder_scan,
    lidar_azimuths_rad,
    points_to_float_bev,
)


class HisafV8PerceptionMixin:
    """See module docstring."""

    # ------------------------------------------------------------------ setup
    def _v8_init_state(self):
        """Lazy per-instance state (called from the first observation)."""
        if getattr(self, "_v8_ready", False):
            return
        cfg = self.cfg
        self._v8_grid = V8BevGrid(
            int(cfg.radar_bev_grid_size),
            float(cfg.radar_bev_x_min),
            float(cfg.radar_bev_x_max),
            float(cfg.radar_bev_y_min),
            float(cfg.radar_bev_y_max),
            sigma=float(cfg.radar_bev_gaussian_sigma),
            cutoff_sigmas=float(cfg.radar_bev_gaussian_cutoff_sigmas),
        )
        self._v8_source = str(getattr(cfg, "v8_bev_source", "lidar")).lower()
        self._v8_oracle_render = str(getattr(cfg, "v8_oracle_render", "lidar")).lower()
        if self._v8_source not in ("lidar", "godview"):
            raise RuntimeError(f"[HiSAF][V8] unknown v8_bev_source={self._v8_source}")
        if self._v8_oracle_render not in ("lidar", "godview"):
            raise RuntimeError(f"[HiSAF][V8] unknown v8_oracle_render={self._v8_oracle_render}")
        lcfg = getattr(cfg, "hisaf_lidar", None)
        if lcfg is None:
            raise RuntimeError("[HiSAF][V8] cfg.hisaf_lidar missing")
        off = tuple(float(v) for v in lcfg.offset.pos)
        self._v8_origin_b = torch.tensor([off[0], off[1]], device=self.device, dtype=torch.float32)
        self._v8_num_az = int(getattr(lcfg.pattern_cfg, "num_azimuths", 360))
        self._v8_elev = tuple(float(v) for v in getattr(lcfg.pattern_cfg, "elevations_deg", (0.0,)))
        self._v8_az_world = lidar_azimuths_rad(self._v8_num_az, device=self.device, dtype=torch.float32)
        self._v8_max_range = float(lcfg.max_distance)
        self._v8_z_min = float(getattr(cfg, "v8_lidar_z_min", 0.05))
        self._v8_z_max = float(getattr(cfg, "v8_lidar_z_max", 1.0))
        self._v8_noise_std = float(os.environ.get("HISAF_V8_LIDAR_NOISE_STD", getattr(cfg, "v8_lidar_range_noise_std", 0.0)))
        self._v8_dropout = float(os.environ.get("HISAF_V8_LIDAR_DROPOUT", getattr(cfg, "v8_lidar_dropout_prob", 0.0)))
        self._v8_check_every = int(os.environ.get("HISAF_V8_SCAN_CHECK", str(int(getattr(cfg, "v8_scan_check_every", 0)))))
        self._v8_dump_dir = os.environ.get("HISAF_V8_DUMP_DIR", "").strip()
        self._v8_dump_every = max(1, int(os.environ.get("HISAF_V8_DUMP_EVERY", "25")))
        self._v8_dump_n = max(1, int(os.environ.get("HISAF_V8_DUMP_N", "4")))
        self._v8_dump_max = int(os.environ.get("HISAF_V8_DUMP_MAX", "40"))
        self._v8_dump_count = 0
        self._v8_step = 0
        self._v8_radii_buf = None
        self._v8_oracle_itv = None
        self._v8_last_pts_b = None
        self._v8_last_pts_ok = None
        self._v8_last_analytic = None
        self._v8_t_bev_ms = 0.0
        self._v8_t_oracle_ms = 0.0
        self._v8_ready = True
        if self._v8_dump_dir:
            os.makedirs(self._v8_dump_dir, exist_ok=True)
        print(
            "[HiSAF][V8] perception active:",
            f"source={self._v8_source}",
            f"oracle_render={self._v8_oracle_render}",
            f"grid={self._v8_grid.G}x{self._v8_grid.G}",
            f"window=[{self._v8_grid.x_min},{self._v8_grid.x_max}]x[{self._v8_grid.y_min},{self._v8_grid.y_max}]",
            f"spacing={self._v8_grid.sx:.4f}m sigma={self._v8_grid.sigma} cutoff={self._v8_grid.cutoff:.3f}m",
            f"azimuths={self._v8_num_az} elevations_deg={self._v8_elev} max_range={self._v8_max_range}",
            f"z_band=[{self._v8_z_min},{self._v8_z_max}] noise_std={self._v8_noise_std} dropout={self._v8_dropout}",
            f"scan_check_every={self._v8_check_every}",
            f"dump_dir={self._v8_dump_dir or '-'}",
        )

    # ------------------------------------------------------------ geometry
    def _v8_root_xy_yaw(self):
        root_pos = self.robot.data.root_pos_w.torch
        yaw = self._get_yaw_from_quat_xyzw(self.robot.data.root_quat_w.torch)
        return root_pos, yaw

    def _v8_world_to_body(self, rel_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """rel_w [N, ..., 2] world-frame offsets -> body (yaw) frame; yaw [N]."""
        shp = [yaw.shape[0]] + [1] * (rel_w.ndim - 2)
        c = torch.cos(yaw).reshape(shp)
        s = torch.sin(yaw).reshape(shp)
        xw = rel_w[..., 0]
        yw = rel_w[..., 1]
        return torch.stack([c * xw + s * yw, -s * xw + c * yw], dim=-1)

    def _v8_oracle_radii(self, n_cols: int) -> torch.Tensor:
        """Physical (mesh) radii in the shared column order. Cached."""
        cached = self._v8_radii_buf
        if cached is not None and int(cached.shape[0]) == n_cols:
            return cached
        r_obs = float(getattr(self.cfg, "obstacle_physical_radius", self.cfg.obstacle_radius))
        r_dis = float(getattr(self.cfg, "distractor_physical_radius", getattr(self.cfg, "distractor_radius", 0.30)))
        vals = [r_obs]
        if bool(getattr(self, "multi_dynamic_enabled", False)) and hasattr(self, "multi_obstacle_pos_w"):
            vals = vals + [r_obs] * int(self.multi_obstacle_pos_w.shape[1])
        if bool(getattr(self.cfg, "distractor_enabled", False)) and hasattr(self, "distractor_pos_w"):
            vals = vals + [r_dis] * int(self.distractor_pos_w.shape[1])
        if not len(vals) == n_cols:
            raise RuntimeError(
                f"[HiSAF][V8] radius vector length {len(vals)} != snapshot columns {n_cols}; "
                "column order of _gather_obstacle_centers_b / _hisaf_oracle_future_centers changed."
            )
        out = torch.tensor(vals, device=self.device, dtype=torch.float32)
        self._v8_radii_buf = out
        return out

    # ------------------------------------------------------------- sensor
    def _v8_lidar_points_b(self):
        """LiDAR hits -> body-frame 2-D points [N, R, 2] + valid [N, R]."""
        sensor = getattr(self, "hisaf_lidar", None)
        if sensor is None:
            raise RuntimeError("[HiSAF][V8] hisaf_lidar sensor was not created in _setup_scene")
        hits_w = sensor.data.ray_hits_w
        if hits_w is not None:
            hits_w = hits_w.torch  # Isaac Lab 3.0: ProxyArray -> [N, R, 3]
        if hits_w is None or hits_w.ndim != 3 or int(hits_w.shape[0]) != self.num_envs:
            raise RuntimeError(f"[HiSAF][V8] unexpected ray_hits_w: {None if hits_w is None else tuple(hits_w.shape)}")
        root_pos, yaw = self._v8_root_xy_yaw()
        finite = torch.isfinite(hits_w).all(dim=-1)
        hz = hits_w[..., 2]
        z_above = hz - self.scene.env_origins[:, 2:3]
        band = (z_above > self._v8_z_min) & (z_above < self._v8_z_max)
        rel_w = hits_w[..., :2] - root_pos[:, None, :2]
        rel_w = torch.where(finite.unsqueeze(-1), rel_w, torch.zeros_like(rel_w))
        pts_b = self._v8_world_to_body(rel_w, yaw)
        valid = finite & band
        if self._v8_noise_std > 0.0:
            # along-ray range noise: scale the vector from the sensor origin
            v = pts_b - self._v8_origin_b[None, None, :]
            rng = torch.norm(v, dim=-1, keepdim=True).clamp_min(1e-6)
            n = torch.randn(rng.shape, device=pts_b.device, dtype=pts_b.dtype) * self._v8_noise_std
            pts_b = pts_b + v / rng * n
        if self._v8_dropout > 0.0:
            keep = torch.rand(valid.shape, device=valid.device) >= self._v8_dropout
            valid = valid & keep
        return pts_b, valid

    def _v8_analytic_scan_b(self, centers_b: torch.Tensor, valid: torch.Tensor, yaw: torch.Tensor):
        """Analytic LiDAR-view scan from the CURRENT pose of body-frame circle centres."""
        radii = self._v8_oracle_radii(int(centers_b.shape[1]))
        origin = self._v8_origin_b[None, :].expand(int(yaw.shape[0]), -1)
        return analytic_cylinder_scan(self._v8_az_world, yaw, origin, centers_b, radii, valid, self._v8_max_range)

    def _v8_analytic_current_bev(self) -> torch.Tensor:
        """Analytic C_t from task-level obstacle state (the k=0 oracle render)."""
        root_pos, yaw = self._v8_root_xy_yaw()
        centers_b, valid = self._gather_obstacle_centers_b(root_pos)
        hits, ok = self._v8_analytic_scan_b(centers_b, valid, yaw)
        return points_to_float_bev(self._v8_grid, hits, ok)

    # -------------------------------------------------------- observation
    def _build_radar_bev_observation(self) -> torch.Tensor:
        self._v8_init_state()
        self._v8_step += 1
        if self._v8_source == "godview":
            return self._build_radar_bev_gaussian_observation()
        timed = self._v8_check_every > 0 and (self._v8_step % self._v8_check_every == 0)
        if timed and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pts_b, valid = self._v8_lidar_points_b()
        bev = points_to_float_bev(self._v8_grid, pts_b, valid)
        self.radar_bev_obs[:] = bev
        if timed and torch.cuda.is_available():
            torch.cuda.synchronize()
        self._v8_t_bev_ms = (time.perf_counter() - t0) * 1000.0
        self._v8_last_pts_b = pts_b
        self._v8_last_pts_ok = valid
        if timed:
            self._v8_scan_check(bev, pts_b, valid)
        if self._v8_dump_dir and (self._v8_step % self._v8_dump_every == 0) and self._v8_dump_count < self._v8_dump_max:
            self._v8_pending_dump = True
        return self.radar_bev_obs

    # --------------------------------------------------------- oracle maps
    def _build_oracle_future_maps(self) -> torch.Tensor:
        self._v8_init_state()
        if self._v8_oracle_render == "godview":
            maps = super()._build_oracle_future_maps()
            self._v8_maybe_dump(maps)
            return maps
        itv = self._v8_oracle_itv
        if itv is None:
            itv = int(os.environ.get("HISAF_ROLLOUT_INTERVAL_STEPS", "10"))
            self._v8_oracle_itv = itv
            print(f"[HiSAF][V8][Oracle] lidar-view future maps: k={int(getattr(self.cfg, 'radar_bev_oracle_k', 5))} interval_steps={itv}")
        k_steps = int(getattr(self.cfg, "radar_bev_oracle_k", 5))
        t0 = time.perf_counter()
        snaps = self._hisaf_oracle_future_centers(k_steps, itv)
        root_pos, yaw = self._v8_root_xy_yaw()
        maps = []
        for centers_w, valid in snaps:
            rel = centers_w - root_pos[:, None, :2]
            centers_b = self._v8_world_to_body(rel, yaw)
            hits, ok = self._v8_analytic_scan_b(centers_b, valid, yaw)
            maps.append(points_to_float_bev(self._v8_grid, hits, ok))
        out = torch.cat(maps, dim=-1)
        self._v8_t_oracle_ms = (time.perf_counter() - t0) * 1000.0
        self._v8_maybe_dump(out)
        return out

    # ---------------------------------------------------------- self-check
    @staticmethod
    def _v8_row_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a = a - a.mean(dim=1, keepdim=True)
        b = b - b.mean(dim=1, keepdim=True)
        den = torch.sqrt((a * a).sum(1) * (b * b).sum(1))
        return (a * b).sum(1) / den.clamp_min(1e-12)

    def _v8_scan_check(self, bev_sensor: torch.Tensor, pts_b: torch.Tensor, valid: torch.Tensor):
        with torch.no_grad():
            ana = self._v8_analytic_current_bev()
            self._v8_last_analytic = ana
            G = self._v8_grid.G
            var_ok = (bev_sensor.std(dim=1) > 1e-6) & (ana.std(dim=1) > 1e-6)
            r = self._v8_row_corr(bev_sensor, ana)
            r_all = r[var_ok]
            reset_mask = getattr(self, "episode_length_buf", None)
            if reset_mask is not None:
                jr = (reset_mask == 0) & var_ok
                r_reset = r[jr]
            else:
                r_reset = r[:0]
            mad = (bev_sensor - ana).abs().mean().item()
            occ_s = (bev_sensor > 0.999).float().sum(1).mean().item()
            occ_a = (ana > 0.999).float().sum(1).mean().item()
            npts = valid.float().sum(1).mean().item()
            bad = int((r_all < 0.9).sum().item()) if r_all.numel() else 0
            base_z = float((self.robot.data.root_pos_w.torch[:, 2] - self.scene.env_origins[:, 2]).mean().item())
            empty = int((~var_ok).sum().item())
            msg = (
                f"[HiSAF][V8][scan] step={self._v8_step} corr_all={r_all.mean().item() if r_all.numel() else float('nan'):.4f}"
                f" (min {r_all.min().item() if r_all.numel() else float('nan'):.3f}, bad<0.9: {bad}/{int(r_all.numel())}, empty_maps={empty})"
                f" corr_reset={r_reset.mean().item() if r_reset.numel() else float('nan'):.4f} (n={int(r_reset.numel())})"
                f" mean|d|={mad:.4f} peak_nodes sensor={occ_s:.1f} analytic={occ_a:.1f}"
                f" pts/env={npts:.1f} base_z={base_z:.3f} t_bev={self._v8_t_bev_ms:.2f}ms t_oracle={self._v8_t_oracle_ms:.2f}ms"
            )
            print(msg)

    # --------------------------------------------------------------- dumps
    def _v8_maybe_dump(self, oracle_maps: torch.Tensor):
        if not getattr(self, "_v8_pending_dump", False):
            return
        self._v8_pending_dump = False
        try:
            import numpy as np
        except Exception:
            return
        with torch.no_grad():
            n = min(self._v8_dump_n, self.num_envs)
            G = self._v8_grid.G
            K = int(getattr(self.cfg, "radar_bev_oracle_k", 5))
            root_pos, yaw = self._v8_root_xy_yaw()
            centers_b, valid = self._gather_obstacle_centers_b(root_pos)
            ana = self._v8_analytic_current_bev() if self._v8_source == "lidar" else self.radar_bev_obs
            pts = self._v8_last_pts_b
            ok = self._v8_last_pts_ok
            d = {
                "step": int(self._v8_step),
                "grid": np.array([G, self._v8_grid.x_min, self._v8_grid.x_max, self._v8_grid.y_min, self._v8_grid.y_max], dtype=np.float32),
                "bev_obs": self.radar_bev_obs[:n].reshape(n, G, G).cpu().numpy(),
                "bev_analytic": ana[:n].reshape(n, G, G).cpu().numpy(),
                "oracle": oracle_maps[:n].reshape(n, K, G, G).cpu().numpy(),
                "centers_b": centers_b[:n].cpu().numpy(),
                "centers_valid": valid[:n].cpu().numpy(),
                "radii": self._v8_oracle_radii(int(centers_b.shape[1])).cpu().numpy(),
                "root_xy_yaw": torch.cat([root_pos[:n, :2] - self.scene.env_origins[:n, :2], yaw[:n, None]], dim=1).cpu().numpy(),
                "scenario": self.scenario_ids[:n].cpu().numpy() if hasattr(self, "scenario_ids") else np.zeros(n),
                "episode_len": self.episode_length_buf[:n].cpu().numpy() if hasattr(self, "episode_length_buf") else np.zeros(n),
            }
            if pts is not None and ok is not None:
                d["points_b"] = pts[:n].cpu().numpy()
                d["points_ok"] = ok[:n].cpu().numpy()
            path = os.path.join(self._v8_dump_dir, f"v8_dump_{self._v8_dump_count:04d}_step{self._v8_step:06d}.npz")
            np.savez_compressed(path, **d)
            self._v8_dump_count += 1
            if self._v8_dump_count in (1, self._v8_dump_max):
                print(f"[HiSAF][V8][dump] wrote {path}")
