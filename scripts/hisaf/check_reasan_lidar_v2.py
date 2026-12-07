"""Validate the REASAN-v2 sensor against the fairness fixes (2026-09-02). Run with isaaclab.sh -p, e.g.
  python scripts/hisaf/check_reasan_lidar_v2.py --num_envs 4 --scn 17
Checks: (a) Distractor.* visible (P0-2), (b) body-yaw ray frame (P0-4), (c) which obstacle pose the filter saw (P1-2)."""

import argparse
import math

import sys

from hisaf.compat import strip_legacy_launcher_flags  # Isaac Lab 3.0: drop 2.x --headless/--enable_cameras flags

sys.argv, _legacy_flags = strip_legacy_launcher_flags(sys.argv)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--scn", type=int, default=17)
parser.add_argument("--steps", type=int, default=60)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import hisaf.reasan_compat.reasan_v8_tasks  # noqa: F401,E402

TASK = f"Isaac-HiSAF-Go2-Avoidance-VelHist-Scn{args.scn}REASANv2-Direct-v0"
env_cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
env_cfg.force_scenario = args.scn
env_cfg.distractor_enabled = True
env_cfg.seed = 42
env = gym.make(TASK, cfg=env_cfg)
raw = env.unwrapped
zeros = torch.zeros(raw.num_envs, 9, device=raw.device)


def yaw_of(q):  # Isaac Lab 3.0: (x, y, z, w)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def ring_min(sensor):  # [N,180] min over the 3 rings, metres, 6 = no hit
    d = torch.norm(sensor.data.ray_hits_w.torch - raw.robot.data.root_pos_w.torch[:, None, :], dim=-1)
    return d.nan_to_num(nan=6.0, posinf=6.0, neginf=6.0).clip(0.0, 6.0).reshape(raw.num_envs, 3, 180).min(dim=1).values


def body_index(target_xy, robot_xy, yaw):  # ray index of a world point in BODY frame (ray k = -180+2k deg)
    ang = math.degrees(math.atan2(target_xy[1] - robot_xy[1], target_xy[0] - robot_xy[0]) - yaw)
    return int(round(((ang + 180.0) % 360.0) / 2.0)) % 180


def world_index(target_xy, robot_xy):
    return body_index(target_xy, robot_xy, 0.0)


# ---- record what the filter actually consumed (P1-2) ------------------------------------------
records = []
_orig_build = raw._build_reasan_proprio_and_ray


def _recording_build():
    proprio, rays = _orig_build()
    records.append((rays[0].detach().clone() * 3.0, raw.obstacle_pos_w[0, :2].clone(), raw.obstacle_active[0].item(),
                    raw.robot.data.root_pos_w.torch[0, :2].clone(), float(yaw_of(raw.robot.data.root_quat_w.torch[0:1])[0])))
    return proprio, rays


raw._build_reasan_proprio_and_ray = _recording_build

env.reset()
env.step(zeros)
old, new = raw.reasan_lidar, raw.reasan_lidar_v2
print("\n[check] old targets:", [str(getattr(t, "prim_expr", t)) for t in old.cfg.mesh_prim_paths])
print("[check] v2  targets:", [str(getattr(t, "prim_expr", t)) for t in new.cfg.mesh_prim_paths],
      "| rotate_yaw_directions =", getattr(new.cfg, "rotate_yaw_directions", None))

d_old, d_new = ring_min(old), ring_min(new)
print("[a] rays with a hit (<5.99 m) per env  old:", (d_old < 5.99).sum(1).tolist(), " v2:", (d_new < 5.99).sum(1).tolist())
p0 = raw.robot.data.root_pos_w.torch[0, :2].tolist()
yaw0 = float(yaw_of(raw.robot.data.root_quat_w.torch[0:1])[0])
dis = [(raw.distractor_pos_w[0, j, :2].tolist()) for j in range(raw.distractor_pos_w.shape[1]) if bool(raw.distractor_active[0, j])]
dis.sort(key=lambda xy: math.hypot(xy[0] - p0[0], xy[1] - p0[1]))
r_dis = float(getattr(raw.cfg, "distractor_radius", 0.30))
print(f"[a] env0 robot=({p0[0]:.2f},{p0[1]:.2f}) yaw={math.degrees(yaw0):.1f} deg, {len(dis)} active distractors; nearest 3:")
for xy in dis[:3]:
    k = body_index(xy, p0, yaw0)
    pred = math.hypot(xy[0] - p0[0], xy[1] - p0[1]) - r_dis
    print(f"      distractor ({xy[0]:.2f},{xy[1]:.2f}) body-ray {k:3d}: predicted surface {pred:.2f} m | v2 reads {d_new[0, k]:.2f} | old reads {d_old[0, k]:.2f}")

# ---- (b) rotate env0 by +90 deg: body-fixed rays shift by -45 indices, world-fixed rays do not -------
target = dis[0] if dis else None
root = raw.robot.data.root_state_w.torch.clone()
new_yaw = torch.full((raw.num_envs,), yaw0 + math.pi / 2, device=raw.device)
root[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(new_yaw), torch.zeros_like(new_yaw), new_yaw)
raw.robot.write_root_pose_to_sim_index(root_pose=root[:, :7])
env.step(zeros)
d_old2, d_new2 = ring_min(old), ring_min(new)
p1 = raw.robot.data.root_pos_w.torch[0, :2].tolist()
yaw1 = float(yaw_of(raw.robot.data.root_quat_w.torch[0:1])[0])
if target is not None:
    kb, kw = body_index(target, p1, yaw1), world_index(target, p1)
    pred = math.hypot(target[0] - p1[0], target[1] - p1[1]) - r_dis
    print(f"[b] after yaw -> {math.degrees(yaw1):.1f} deg: nearest distractor predicted {pred:.2f} m")
    print(f"      body-frame index {kb:3d}: v2 reads {d_new2[0, kb]:.2f} (expect ~{pred:.2f})   old reads {d_old2[0, kb]:.2f}")
    print(f"      world-frame index {kw:3d}: v2 reads {d_new2[0, kw]:.2f}                  old reads {d_old2[0, kw]:.2f} (old has no distractor target: 6.00 expected)")

# ---- (c) obstacle pose seen by the filter: current (synced-before-read) vs previous (one-step lag) ----
records.clear()
env.reset()
r_obs = float(getattr(raw.cfg, "obstacle_physical_radius", 0.35))
for _ in range(args.steps):
    env.step(zeros)
err_now, err_prev = [], []
for t in range(1, len(records)):
    rays, opos, active, rpos, yaw = records[t]
    if not active:
        continue
    opos_prev = records[t - 1][1]
    for opos_h, bucket in ((opos, err_now), (opos_prev, err_prev)):
        pred = math.hypot(opos_h[0] - rpos[0], opos_h[1] - rpos[1]) - r_obs
        if pred < 2.6:
            k = body_index(opos_h.tolist(), rpos.tolist(), yaw)
            bucket.append(abs(float(rays[k]) - pred))
n = min(len(err_now), len(err_prev))
if n > 0:
    print(f"[c] {n} steps with the mover inside 2.6 m: mean |ray - analytic| using CURRENT obstacle pose = {sum(err_now)/len(err_now):.3f} m,"
          f" using PREVIOUS pose = {sum(err_prev)/len(err_prev):.3f} m  (smaller = what the filter saw)")
else:
    print("[c] mover never came within 2.6 m in", args.steps, "steps; rerun with --steps 200")
env.close()
simulation_app.close()
