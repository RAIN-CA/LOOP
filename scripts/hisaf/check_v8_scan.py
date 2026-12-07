"""V8 perception smoke test (no model, no training).

Runs a V8 task for a few hundred env steps with a forward-biased scripted
command, and reports:
  * sensor BEV vs analytic BEV agreement (corr, incl. just-reset envs)
  * obs width / oracle tail layout, persistence corr(C_t, T_1)
  * occupancy density (for HISAF_BEV_SUP_OCC_BETA), ray hit counts, base height
  * per-step wall time, BEV / oracle build time, GPU memory
  * optional npz dumps (--dump_dir) for render_v8_dump.py

Usage (server):
  source scripts/hisaf/_hisaf_bootstrap.sh
  "${HISAF_PY}" scripts/hisaf/check_v8_scan.py --num_envs 16 --steps 200 --dump_dir outputs/v8_check/dump
"""

from __future__ import annotations

import argparse
import os
import time

import sys

from hisaf.compat import strip_legacy_launcher_flags  # Isaac Lab 3.0: drop 2.x --headless/--enable_cameras flags

sys.argv, _legacy_flags = strip_legacy_launcher_flags(sys.argv)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-HiSAF-Go2-Avoidance-VelHist-OracleV8-Direct-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--check_every", type=int, default=10)
parser.add_argument("--dump_dir", type=str, default="")
parser.add_argument("--dump_every", type=int, default=20)
parser.add_argument("--scenario", type=int, default=-1, help="force_scenario (-1 = task default)")
parser.add_argument("--seed", type=int, default=7)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.dump_dir:
    os.environ["HISAF_V8_DUMP_DIR"] = args.dump_dir
    os.environ["HISAF_V8_DUMP_EVERY"] = str(int(args.dump_every))
    os.environ.setdefault("HISAF_V8_DUMP_N", "4")
os.environ["HISAF_V8_SCAN_CHECK"] = str(int(args.check_every))
os.environ.setdefault("HISAF_ENABLED_SCENARIOS", "1,2,3,4,5,6,7,8,15,16")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import hisaf.tasks  # noqa: E402,F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402


def _corr_rows(a, b):
    a = a - a.mean(dim=1, keepdim=True)
    b = b - b.mean(dim=1, keepdim=True)
    den = torch.sqrt((a * a).sum(1) * (b * b).sum(1)).clamp_min(1e-12)
    return (a * b).sum(1) / den


def main():
    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = int(args.seed)
    if args.scenario >= 0 and hasattr(env_cfg, "force_scenario"):
        env_cfg.force_scenario = int(args.scenario)
    if hasattr(env_cfg, "v8_scan_check_every"):
        env_cfg.v8_scan_check_every = int(args.check_every)
    print("[V8CHECK] task:", args.task)
    print("[V8CHECK] cfg window:", env_cfg.radar_bev_x_min, env_cfg.radar_bev_x_max, env_cfg.radar_bev_y_min, env_cfg.radar_bev_y_max,
          "grid:", env_cfg.radar_bev_grid_size, "obs:", env_cfg.observation_space,
          "distractor_y:", getattr(env_cfg, "distractor_y_abs_min", None), getattr(env_cfg, "distractor_y_abs_max", None),
          "gaussian_enabled:", getattr(env_cfg, "radar_bev_gaussian_enabled", None),
          "source:", getattr(env_cfg, "v8_bev_source", None), "oracle_render:", getattr(env_cfg, "v8_oracle_render", None))
    # cross-check the model-side env vars (train/eval scripts export these)
    for name, want in (("HISAF_BEV_XMIN", env_cfg.radar_bev_x_min), ("HISAF_BEV_XMAX", env_cfg.radar_bev_x_max),
                       ("HISAF_BEV_YMIN", env_cfg.radar_bev_y_min), ("HISAF_BEV_YMAX", env_cfg.radar_bev_y_max)):
        got = os.environ.get(name, "")
        if got and abs(float(got) - float(want)) > 1e-6:
            print(f"[V8CHECK][WARN] {name}={got} but task cfg says {want}")
    g = os.environ.get("HISAF_MODEL_GRID_SIZE", "")
    if g and int(g) != int(env_cfg.radar_bev_grid_size):
        print(f"[V8CHECK][WARN] HISAF_MODEL_GRID_SIZE={g} but task grid is {env_cfg.radar_bev_grid_size}")

    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    dev = uenv.device
    obs, _ = env.reset()
    o = obs["policy"] if isinstance(obs, dict) else obs
    n_cells = int(env_cfg.radar_bev_grid_size) ** 2
    k = int(getattr(env_cfg, "radar_bev_oracle_k", 5))
    print(f"[V8CHECK] obs shape={tuple(o.shape)} expected width={int(env_cfg.observation_space)}")
    assert int(o.shape[-1]) == int(env_cfg.observation_space), "obs width mismatch"
    lid = getattr(uenv, "hisaf_lidar", None)
    if lid is not None:
        print(f"[V8CHECK] lidar num_rays={lid.num_rays} ray_hits_w={tuple(lid.data.ray_hits_w.torch.shape)}")
    base_z = (uenv.robot.data.root_pos_w.torch[:, 2] - uenv.scene.env_origins[:, 2])
    print(f"[V8CHECK] base height above ground at reset: mean={base_z.mean().item():.3f} min={base_z.min().item():.3f} max={base_z.max().item():.3f}")

    N = uenv.num_envs
    step_times = []
    persist = []
    dens_pos = []
    dens_half = []
    t_bev = []
    t_orc = []
    for step in range(int(args.steps)):
        logits = torch.zeros(N, 9, device=dev)
        logits[:, 2] = 5.0  # vx = +2 m/s
        logits[:, 4] = 5.0  # vy = 0
        logits[:, 7] = 5.0  # wz neutral (goal_heading mode ignores it)
        side = torch.rand(N, device=dev)
        logits[side < 0.15, 4] = 0.0
        logits[side < 0.15, 3] = 5.0
        logits[(side >= 0.15) & (side < 0.30), 4] = 0.0
        logits[(side >= 0.15) & (side < 0.30), 5] = 5.0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        obs, rew, term, trunc, info = env.step(logits)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        o = obs["policy"] if isinstance(obs, dict) else obs
        cur = o[:, :n_cells]
        tail1 = o[:, -k * n_cells : -(k - 1) * n_cells] if k > 1 else o[:, -n_cells:]
        ok = (cur.std(1) > 1e-6) & (tail1.std(1) > 1e-6)
        if ok.any():
            persist.append(_corr_rows(cur[ok], tail1[ok]).mean().item())
        dens_pos.append((cur > 0.0).float().mean().item())
        dens_half.append((cur > 0.5).float().mean().item())
        t_bev.append(float(getattr(uenv, "_v8_t_bev_ms", 0.0)))
        t_orc.append(float(getattr(uenv, "_v8_t_oracle_ms", 0.0)))
    warm = max(1, len(step_times) // 5)
    st = step_times[warm:]
    print("[V8CHECK] ===== summary =====")
    print(f"[V8CHECK] env.step wall: mean={sum(st)/len(st)*1000:.2f} ms  (num_envs={N}, incl. physics; warmup {warm} steps dropped)")
    print(f"[V8CHECK] BEV build {sum(t_bev[warm:])/len(t_bev[warm:]):.2f} ms/step (timed only on check steps), oracle build {sum(t_orc[warm:])/len(t_orc[warm:]):.2f} ms/step")
    print(f"[V8CHECK] persistence corr(C_t, T_1): mean={sum(persist)/max(len(persist),1):.4f}  (V6.1 god-view scn17 was ~0.87 at k=1; lidar targets keep the same construction)")
    print(f"[V8CHECK] C_t density: cells>0 {100*sum(dens_pos)/len(dens_pos):.1f}%  cells>0.5 {100*sum(dens_half)/len(dens_half):.1f}%  (V6.1 +-2m gaussian ~20% >0; used for OCC_BETA)")
    if torch.cuda.is_available():
        print(f"[V8CHECK] GPU max allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB")
    if args.dump_dir:
        print(f"[V8CHECK] dumps in {args.dump_dir}: {len([f for f in os.listdir(args.dump_dir) if f.endswith('.npz')])} files -> render with scripts/hisaf/render_v8_dump.py")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
