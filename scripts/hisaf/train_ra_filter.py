"""Collect rollouts of a trained ray policy and fit an ABS-style reach-avoid value network (2026-09-03).
Port of LeCAR-Lab/ABS legged_gym/scripts/testbed.py --trainRA to the HiSAF pipeline (see hisaf/baselines/ra_filter.py).
Run with isaaclab.sh -p inside the same env vars as training (scripts/hisaf/run_ra_filter.sh), e.g.
  python scripts/hisaf/train_ra_filter.py --checkpoint outputs/paper_results/c2_ray_seed42/checkpoints/agent_320000_final.pt \
      --out outputs/paper_results/c2_ray_seed42/ra/ra_filter.pt --num_envs 1024 --steps 6000
No logs/skrl run directory is created (write/checkpoint intervals are zeroed, like eval.py)."""

import argparse
import os

import sys

from hisaf.compat import strip_legacy_launcher_flags  # Isaac Lab 3.0: drop 2.x --headless/--enable_cameras flags

sys.argv, _legacy_flags = strip_legacy_launcher_flags(sys.argv)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-HiSAF-Go2-Avoidance-VelHist-RayV8-Direct-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--steps", type=int, default=6000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--sectors", type=int, default=36)
parser.add_argument("--hindsight", type=int, default=10)
parser.add_argument("--queue_len", type=int, default=1001)
parser.add_argument("--update_every", type=int, default=20)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--time_batch", type=int, default=200)
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--eps", type=float, default=0.05)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from skrl.utils.runner.torch import Runner  # noqa: E402

import hisaf.baselines.ray_tasks  # noqa: F401,E402
import hisaf.learning.models.hisaf_model_ray  # noqa: F401,E402
from hisaf.baselines.ra_filter import RAValueNet, hindsight_soften, ra_bellman_target, ra_obs_from_policy_obs, reach_margin  # noqa: E402
from hisaf.learning.models.registry import make_hisaf_model  # noqa: E402

# ---- skrl runner with the HiSAF registry model (same mechanism as eval.py / train_bevsup.py) -------------
_orig_generate_models = Runner._generate_models


def _patched_generate_models(self, env, cfg):
    models = _orig_generate_models(self, env, cfg)
    model = make_hisaf_model(env.observation_space, env.action_space, env.device, model_type=os.environ.get("HISAF_MODEL_TYPE", "ray_mlp"))
    target = models["agent"] if isinstance(models, dict) and "agent" in models else models
    target["policy"] = model
    target["value"] = model
    print(f"[HiSAF][RA] policy model class={model.__class__.__name__}")
    return models


Runner._generate_models = _patched_generate_models

agent_cfg = load_cfg_from_registry(args.task, "skrl_cfg_entry_point")
agent_cfg["seed"] = args.seed
agent_cfg["trainer"]["close_environment_at_exit"] = False
agent_cfg["agent"]["experiment"]["write_interval"] = 0
agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.seed = args.seed
env = gym.make(args.task, cfg=env_cfg)
raw_env = env.unwrapped
env = SkrlVecEnvWrapper(env, ml_framework="torch")
runner = Runner(env, agent_cfg)
runner.agent.load(args.checkpoint)
runner.agent.set_running_mode("eval")
agent = runner.agent
dev = raw_env.device
N = int(raw_env.num_envs)
r_goal = float(getattr(raw_env.cfg, "reached_goal_radius", 0.7))
S = int(args.sectors)
print(f"[HiSAF][RA] envs={N} steps={args.steps} sectors={S} hindsight={args.hindsight} queue={args.queue_len} r_goal={r_goal}")

# ---- streaming queue (ring buffer, materialised in time order at update time) -----------------------------
Q = int(args.queue_len)
s_buf = torch.zeros(Q, N, S + 5, device=dev)
g_buf = torch.zeros(Q, N, device=dev)
l_buf = torch.zeros(Q, N, device=dev)
d_buf = torch.zeros(Q, N, dtype=torch.bool, device=dev)
c_buf = torch.zeros(Q, N, dtype=torch.bool, device=dev)
r_buf = torch.zeros(Q, N, dtype=torch.bool, device=dev)  # goal reached at this (terminal) step
ptr, count = 0, 0
net = RAValueNet(S + 5).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
stats = {}


def ordered():
    idx = (ptr + torch.arange(Q, device=dev)) % Q  # oldest -> newest
    return s_buf[idx], g_buf[idx], l_buf[idx], d_buf[idx], c_buf[idx], r_buf[idx]


def update():
    s, g, l, d, c, r = ordered()
    g_hs = hindsight_soften(g, d, c, int(args.hindsight))
    losses, fs, fr, nf, nr = [], 0.0, 0.0, 0.0, 0.0
    for _ in range(int(args.epochs)):
        for a in range(0, Q - 1, int(args.time_batch)):
            b = min(a + int(args.time_batch), Q - 1)
            v_old = net(s[a:b])
            with torch.no_grad():
                v_next = net(s[a + 1 : b + 1])
                target = ra_bellman_target(v_next, d[a + 1 : b + 1], g_hs[a + 1 : b + 1], l[a:b], reach_next=r[a + 1 : b + 1])
            loss = 100.0 * torch.mean((v_old - target) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            with torch.no_grad():
                gn = g[a + 1 : b + 1] > 0
                ln = d[a + 1 : b + 1] & r[a + 1 : b + 1]  # state right before a goal-reaching terminal
                fs += float((gn & (v_old <= 0)).sum().item()); nf += float(gn.sum().item())
                fr += float((ln & (v_old > 0)).sum().item()); nr += float(ln.sum().item())
    with torch.no_grad():  # diagnostics: mean V before reach / before crash / everywhere, and the deploy-time intervention proxy
        v_all = net(s[:-1])
        pre_reach = d[1:] & r[1:]
        pre_crash = d[1:] & c[1:]
        diag = {"v_prereach": float(v_all[pre_reach].mean().item()) if pre_reach.any() else float("nan"),
                "v_precrash": float(v_all[pre_crash].mean().item()) if pre_crash.any() else float("nan"),
                "v_all": float(v_all.mean().item()), "unsafe_frac": float((v_all > -float(args.eps)).float().mean().item())}
    return {"loss": sum(losses) / max(len(losses), 1), "false_safe": fs / max(nf, 1.0), "false_reach": fr / max(nr, 1.0), "n_fail": nf, "n_reach": nr, **diag}


obs, _ = env.reset()
zeros9 = torch.zeros(N, 9, device=dev)
n_coll, n_done = 0.0, 0.0
for step in range(int(args.steps)):
    with torch.inference_mode():
        outputs = agent.act(obs, timestep=0, timesteps=0)
        actions = outputs[-1].get("mean_actions", outputs[0])
        obs, _, terminated, truncated, _ = env.step(actions)
    done = (terminated.reshape(-1).bool() | truncated.reshape(-1).bool()).clone()
    coll = raw_env._last_collision.reshape(-1).bool().clone()
    reached = raw_env._last_reached_goal.reshape(-1).bool().clone()
    goal_d = torch.norm((raw_env.goal_pos_w - raw_env.robot.data.root_pos_w.torch)[:, :2], dim=-1)
    s_buf[ptr] = ra_obs_from_policy_obs(obs.detach().float(), S)
    g_buf[ptr] = coll.float() * 2.0 - 1.0
    l_buf[ptr] = reach_margin(goal_d, r_goal)
    d_buf[ptr] = done
    c_buf[ptr] = coll
    r_buf[ptr] = reached & done
    ptr = (ptr + 1) % Q
    count += 1
    n_coll += float((done & coll).sum().item()); n_done += float(done.sum().item())
    if count >= Q and (step + 1) % int(args.update_every) == 0:
        stats = update()
    if (step + 1) % 500 == 0:
        print(f"[HiSAF][RA] step {step + 1}/{args.steps} episodes={int(n_done)} collision_rate={n_coll / max(n_done, 1):.3f} "
              + (f"loss={stats['loss']:.4f} false_safe={stats['false_safe']:.3f} false_reach={stats['false_reach']:.3f} (n_fail={int(stats['n_fail'])}, n_reach={int(stats['n_reach'])})"
                 f" V_prereach={stats['v_prereach']:.2f} V_precrash={stats['v_precrash']:.2f} V_all={stats['v_all']:.2f} unsafe_frac={stats['unsafe_frac']:.3f}" if stats else "(warming up)"))

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.save({"state_dict": net.state_dict(), "sectors": S, "eps": float(args.eps), "hidden": 64, "steps": int(args.steps),
            "checkpoint": os.path.abspath(args.checkpoint), "task": args.task, "stats": stats}, args.out)
print(f"[HiSAF][RA] saved {args.out} stats={stats}")
env.close()
simulation_app.close()
