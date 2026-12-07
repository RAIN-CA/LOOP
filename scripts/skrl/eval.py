# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""
HiSAF checkpoint evaluation script for skrl policies.

This script is intentionally separate from train.py/play.py:
  - train.py updates parameters.
  - play.py is primarily interactive/visual validation.
  - eval.py loads a checkpoint, runs inference only, and writes a machine-readable
    evaluation JSON for one scenario.

Typical usage is through project-root eval.sh, which runs eval.py over multiple
scenarios and aggregates a report.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from hisaf.compat import strip_legacy_launcher_flags, yaw_from_quat_xyzw  # torch-only, pre-Kit safe

# Isaac Lab 3.0: --headless / --enable_cameras are no longer AppLauncher flags (headless is the
# default, `--viz kit` opens the viewport). Strip them so the old shell scripts keep working.
sys.argv, _legacy_flags = strip_legacy_launcher_flags(sys.argv)

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Evaluate a HiSAF skrl checkpoint without training.")
parser.add_argument("--num_envs", type=int, default=512, help="Number of parallel envs.")
parser.add_argument("--task", type=str, default="Isaac-HiSAF-Go2-Avoidance-VelHist-Direct-v0", help="Task name.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint.")
parser.add_argument("--steps", type=int, default=100, help="Number of env steps to evaluate.")
parser.add_argument("--action_hold", type=int, default=1, help="Repeat the last policy action for N env steps during evaluation. 1 disables action hold.")
parser.add_argument("--target_episodes", type=int, default=0, help="If >0, stop evaluation once this many episodes (done_count) are collected, for fair fixed-N comparison across models. --steps then acts as an upper bound.")
parser.add_argument("--seed", type=int, default=None, help="Environment seed.")
parser.add_argument("--output_json", type=str, required=True, help="Where to write evaluation JSON.")
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="ML framework used by skrl.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="RL algorithm.",
)
parser.add_argument(
    "--agent",
    type=str,
    default=None,
    help="Agent config entry point. Defaults to skrl_cfg_entry_point for PPO.",
)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# Figure-camera tasks (*OracleCam*) need the RTX camera pipeline (2.x scripts passed --enable_cameras).
if _legacy_flags["enable_cameras"] or os.environ.get("HISAF_FIGURE_CAM", "0") == "1":
    args_cli.enable_cameras = True

# Clear argv for Hydra overrides such as env.force_scenario=3.
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym
import skrl
import torch
from packaging import version

if args_cli.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
else:
    from skrl.utils.runner.jax import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import isaaclab_tasks  # noqa: F401
import hisaf.tasks  # noqa: F401
from hisaf.learning.models.registry import make_hisaf_model


SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    raise SystemExit(1)


if args_cli.agent is None:
    algorithm = args_cli.algorithm.lower()
    agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"
else:
    agent_cfg_entry_point = args_cli.agent
    algorithm = agent_cfg_entry_point.split("_cfg")[0].split("skrl_")[-1].lower()


def _install_hisaf_registry_runner_patch():
    """Patch skrl Runner so eval loads the same HiSAF registry model as train/play."""
    model_type = os.environ.get("HISAF_MODEL_TYPE") or os.environ.get("MODEL_TYPE")
    explicit_enable = os.environ.get("HISAF_USE_TRANSFORMER_MODEL", "0") == "1"
    explicit_disable = os.environ.get("HISAF_DISABLE_REGISTRY_MODEL_PATCH", "0") == "1"

    if explicit_disable:
        print("[HiSAF][Eval] registry model patch disabled by HISAF_DISABLE_REGISTRY_MODEL_PATCH=1")
        return

    if not model_type and not explicit_enable:
        print("[HiSAF][Eval] registry model patch disabled: no HISAF_MODEL_TYPE/MODEL_TYPE set")
        return

    if model_type:
        os.environ["HISAF_MODEL_TYPE"] = model_type
    else:
        os.environ.setdefault("HISAF_MODEL_TYPE", "temporal_predictive_lstm")

    from skrl.utils.runner.torch.runner import Runner as TorchRunner

    if getattr(TorchRunner._generate_models, "_hisaf_eval_patched", False):
        return

    _orig_generate_models = TorchRunner._generate_models

    def _make_hisaf_model_for_env(env):
        model_type_local = os.environ.get("HISAF_MODEL_TYPE", os.environ.get("MODEL_TYPE", "temporal_predictive_lstm"))
        model = make_hisaf_model(
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=env.device,
            model_type=model_type_local,
        )
        print(f"[HiSAF][Eval] HISAF_MODEL_TYPE={model_type_local}")
        print(f"[HiSAF][Eval] Model class={model.__class__.__name__}")
        return model

    def _patched_generate_models(self, env, cfg):
        models = _orig_generate_models(self, env, cfg)
        print("[HiSAF][Eval] skrl generated model keys:", list(models.keys()) if isinstance(models, dict) else type(models))

        if isinstance(models, dict) and "policy" in models and "value" in models:
            model = _make_hisaf_model_for_env(env)
            models["policy"] = model
            models["value"] = model
            print("[HiSAF][Eval] Using HiSAF registry model for direct policy/value")
            return models

        if isinstance(models, dict) and "agent" in models:
            agent_models = models["agent"]
            if isinstance(agent_models, dict) and "policy" in agent_models and "value" in agent_models:
                model = _make_hisaf_model_for_env(env)
                agent_models["policy"] = model
                agent_models["value"] = model
                print("[HiSAF][Eval] Using HiSAF registry model for nested agent policy/value")
                return models

        raise RuntimeError(f"Unsupported skrl model structure in eval: {type(models)} / {models.keys() if isinstance(models, dict) else ''}")

    _patched_generate_models._hisaf_eval_patched = True
    TorchRunner._generate_models = _patched_generate_models
    print("[HiSAF][Eval] Installed HiSAF registry Runner model patch")


def _tensor_sum(x: Any) -> float:
    if x is None:
        return 0.0
    if isinstance(x, dict):
        return float(sum(_tensor_sum(v) for v in x.values()))
    if torch.is_tensor(x):
        return float(x.detach().float().sum().cpu().item())
    try:
        return float(x)
    except Exception:
        return 0.0


def _tensor_numel(x: Any) -> int:
    if x is None:
        return 0
    if isinstance(x, dict):
        return int(sum(_tensor_numel(v) for v in x.values()))
    if torch.is_tensor(x):
        return int(x.numel())
    return 1



def _tensor_bool_flat(x: Any) -> torch.Tensor:
    """Return a flattened bool tensor for terminated/truncated masks."""
    if x is None:
        return torch.zeros(0, dtype=torch.bool)
    if isinstance(x, dict):
        parts = [_tensor_bool_flat(v) for v in x.values()]
        parts = [v for v in parts if v.numel() > 0]
        if not parts:
            return torch.zeros(0, dtype=torch.bool)
        return torch.cat(parts, dim=0)
    if torch.is_tensor(x):
        return x.detach().bool().reshape(-1)
    try:
        return torch.as_tensor(x).bool().reshape(-1)
    except Exception:
        return torch.zeros(0, dtype=torch.bool)


def _raw_bool_attr_flat(obj: Any, name: str, reference: torch.Tensor) -> torch.Tensor:
    """Read raw_env boolean mask and align it with the done mask."""
    val = getattr(obj, name, None)
    if val is None:
        return torch.zeros_like(reference, dtype=torch.bool)

    if torch.is_tensor(val):
        out = val.detach().bool().reshape(-1)
    else:
        try:
            out = torch.as_tensor(val).bool().reshape(-1)
        except Exception:
            return torch.zeros_like(reference, dtype=torch.bool)

    out = out.to(device=reference.device)
    if out.numel() == reference.numel():
        return out

    if out.numel() > reference.numel():
        return out[: reference.numel()]

    padded = torch.zeros_like(reference, dtype=torch.bool)
    padded[: out.numel()] = out
    return padded

def _raw_float_attr_flat(obj: Any, name: str, reference: torch.Tensor, default: float = 0.0) -> torch.Tensor:
    """Read raw_env float vector and align it with the done mask."""
    val = getattr(obj, name, None)
    if val is None:
        return torch.full_like(reference, float(default), dtype=torch.float32)

    if torch.is_tensor(val):
        out = val.detach().float().reshape(-1)
    else:
        try:
            out = torch.as_tensor(val).float().reshape(-1)
        except Exception:
            return torch.full_like(reference, float(default), dtype=torch.float32)

    out = out.to(device=reference.device)
    if out.numel() == reference.numel():
        return out

    if out.numel() > reference.numel():
        return out[: reference.numel()]

    padded = torch.full_like(reference, float(default), dtype=torch.float32)
    padded[: out.numel()] = out
    return padded


def _clone_actions_for_hold(actions: Any) -> Any:
    """Clone cached policy actions before reusing them for action-hold eval."""
    if isinstance(actions, dict):
        return {k: _clone_actions_for_hold(v) for k, v in actions.items()}
    if torch.is_tensor(actions):
        return actions.detach().clone()
    return actions


def _hisaf_fixed_logits(num_envs: int, device, vx_id: int, vy_id: int, wz_id: int) -> torch.Tensor:
    """9-D HiSAF logits selecting one vx/vy/wz class each (env decodes by per-group argmax).
    NOTE: an all-zero vector is NOT neutral -- the env tie-break bias decodes zeros as FORWARD."""
    a = torch.zeros(int(num_envs), 9, device=device, dtype=torch.float32)
    a[:, int(vx_id)] = 1.0
    a[:, 3 + int(vy_id)] = 1.0
    a[:, 6 + int(wz_id)] = 1.0
    return a


class _HisafActionDelayFifo:
    """Per-env action FIFO (ring buffer [d, N, A]) for inference-latency injection.

    HISAF_EVAL_ACTION_DELAY=d: the policy is still queried EVERY step, but the action
    EXECUTED at step t is the one computed at step t-d (VLA-style pipelined latency;
    contrast with --action_hold which lowers the decision rate). While an env has fewer
    than d decisions in flight (first d steps after reset) the neutral STOP action is
    executed: explicit stop logits, because all-zero logits decode as FORWARD.
    reset(done_mask) restarts the warm-up of envs that were reset inside env.step()
    (DirectRLEnv.step resets done envs before computing the returned obs, so done_mask
    marks exactly the envs whose next obs is the first frame of a new episode). One
    global ring pointer suffices: d steps after a reset every slot of that env holds a
    new-episode decision. Buffers are created OUTSIDE torch.inference_mode because
    reset() runs outside it (in-place edits of inference tensors would raise there)."""

    def __init__(self, delay: int, num_envs: int, device, neutral: torch.Tensor):
        self.d = int(delay)
        self.neutral = neutral.detach().clone().to(device=device, dtype=torch.float32)
        self.buf = self.neutral.view(1, 1, -1).repeat(self.d, int(num_envs), 1)
        self.count = torch.zeros(int(num_envs), dtype=torch.long, device=device)
        self.ptr = 0

    def push_pop(self, actions: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(actions):
            raise RuntimeError("[HiSAF][Eval] action delay supports tensor actions only")
        if not tuple(actions.shape) == tuple(self.buf.shape[1:]):
            raise RuntimeError(
                f"[HiSAF][Eval] action delay shape mismatch {tuple(actions.shape)} vs {tuple(self.buf.shape[1:])}"
            )
        old = self.buf[self.ptr].clone()
        self.buf[self.ptr].copy_(actions.detach().to(dtype=self.buf.dtype))
        self.ptr = (self.ptr + 1) % self.d
        ready = (self.count >= self.d).unsqueeze(-1)
        self.count += 1
        return torch.where(ready, old, self.neutral.unsqueeze(0).expand_as(old))

    def reset(self, done_mask: torch.Tensor):
        if done_mask is None or done_mask.numel() == 0:
            return
        m = done_mask.to(device=self.count.device).bool().reshape(-1)
        if not m.numel() == self.count.numel():
            return
        self.count[m] = 0


def _hisaf_make_baseline_policy(name: str, raw_env):
    """HISAF_EVAL_POLICY selector (anything but 'model' skips the skrl runner/checkpoint).
    external  : env decides (e.g. REASAN task), logits are ignored -> zeros
    noadapter : planner pass-through, forward / no lateral / yaw per HISAF_YAW_CONTROL_MODE
    apf | vo  : privileged classical baselines from hisaf.baselines.classical_policies"""
    n = int(raw_env.num_envs)
    dev = raw_env.device
    if name == "external":
        z = torch.zeros(n, 9, device=dev, dtype=torch.float32)
        return lambda obs: z
    if name == "noadapter":
        a = _hisaf_fixed_logits(n, dev, 2, 1, 1)
        return lambda obs: a
    from hisaf.baselines.classical_policies import make_policy
    return make_policy(name, raw_env)


def _safe_float_attr(obj: Any, name: str, default: float = 0.0) -> float:
    val = getattr(obj, name, default)
    if torch.is_tensor(val):
        return float(val.detach().float().sum().cpu().item())
    try:
        return float(val)
    except Exception:
        return float(default)


def _read_force_scenario_from_hydra_args() -> str:
    for item in hydra_args:
        if item.startswith("env.force_scenario="):
            return item.split("=", 1)[1]
    return os.environ.get("HISAF_EVAL_SCENARIO", "<unset>")



def _apply_hisaf_temporal_env_overrides(env_cfg):
    """Synchronize temporal observation hyperparameters from env vars.

    This keeps the task observation interface consistent with the model config:
        model.history_len
        task.radar_bev_history_len
        env_cfg.observation_space

    For VelHistory tasks:
        obs = history_len * 16 * 16 + history_len * 3 + 2

    For non-VelHistory tasks:
        obs = history_len * 16 * 16 + 2
    """
    import os

    def _env_int(*names):
        for name in names:
            value = os.environ.get(name, "").strip()
            if value:
                return int(value)
        return None

    history_len = _env_int("HISAF_RADAR_BEV_HISTORY_LEN", "HISAF_MODEL_HISTORY_LEN")
    if history_len is None:
        return

    if history_len <= 0:
        raise ValueError(f"history_len must be positive, got {history_len}")

    if hasattr(env_cfg, "radar_bev_history_len"):
        env_cfg.radar_bev_history_len = history_len
    else:
        print("[HiSAF][WARN] env_cfg has no radar_bev_history_len")

    grid_size = int(getattr(env_cfg, "radar_bev_grid_size", 16))
    goal_dim = 2
    bev_dim = history_len * grid_size * grid_size

    velocity_enabled = bool(getattr(env_cfg, "radar_bev_velocity_history_enabled", False))
    if os.environ.get("HISAF_VELOCITY_HISTORY_ENABLE", "0").strip() == "1":
        velocity_enabled = True
        if hasattr(env_cfg, "radar_bev_velocity_history_enabled"):
            env_cfg.radar_bev_velocity_history_enabled = True

    velocity_dim = _env_int("HISAF_MODEL_VELOCITY_DIM")
    if velocity_dim is None:
        velocity_dim = int(getattr(env_cfg, "radar_bev_velocity_history_dim", 3))

    obs_dim = bev_dim + goal_dim
    if velocity_enabled:
        obs_dim += history_len * velocity_dim

    if hasattr(env_cfg, "observation_space"):
        env_cfg.observation_space = obs_dim
    else:
        print("[HiSAF][WARN] env_cfg has no observation_space")

    os.environ.setdefault("HISAF_MODEL_HISTORY_LEN", str(history_len))
    os.environ["HISAF_RADAR_BEV_HISTORY_LEN"] = str(history_len)

    print(
        "[HiSAF] temporal env override:",
        f"history_len={history_len}",
        f"grid_size={grid_size}",
        f"velocity_enabled={velocity_enabled}",
        f"velocity_dim={velocity_dim}",
        f"observation_space={obs_dim}",
    )


# ==== passing-side recorder (gated by env HISAF_RECORD_TRAJ; 不设=零影响) ====
_PS = {"on": False}
def _ps_init(raw_env):
    import os as _os
    path = _os.environ.get("HISAF_RECORD_TRAJ")
    if not path:
        _PS["on"] = False; return
    import torch as _t
    n = int(raw_env.num_envs); dev = raw_env.device
    _PS.update(on=True, path=path, n=n,
        best=_t.full((n,), float("inf"), device=dev),
        dmin=_t.zeros(n, device=dev),
        smin=_t.zeros(n, device=dev),
        mindist=_t.full((n,), float("inf"), device=dev),
        saw=_t.zeros(n, dtype=_t.bool, device=dev),
        counts={"front": 0, "behind": 0, "no_cross": 0, "failed": 0},
        counts_s={"front": 0, "behind": 0, "no_cross": 0, "failed": 0},
        msum=0.0, msqsum=0.0, mcnt=0,
        ntraj=min(n, 8), samples=[], sample_cap=18,
        traj=[[] for _ in range(min(n, 8))])
    print("[HiSAF][PassingSide] recording ON -> " + path)
def _ps_step(raw_env):
    if not _PS.get("on"): return
    import torch as _t
    with _t.no_grad():
        rp = raw_env.robot.data.root_pos_w.torch[:, :2]
        op = raw_env.obstacle_pos_w[:, :2]; ov = raw_env.obstacle_vel_w[:, :2]
        gd = raw_env.command_dir_w[:, :2]
        ld = _t.stack((-gd[:, 1], gd[:, 0]), dim=-1)
        rel = op - rp
        along = (rel * gd).sum(-1); lat = (rel * ld).sum(-1); lspd = (ov * ld).sum(-1)
        active = raw_env.obstacle_active.bool()
        ovn = ov.norm(dim=-1).clamp_min(1.0e-6)
        vhat = ov / ovn.unsqueeze(-1)
        s = ((rp - op) * vhat).sum(-1)
        dist = rel.norm(dim=-1)
        d = lat * lspd
        cand = active & (lspd.abs() > 0.05)
        with _t.inference_mode(False):
            _PS["saw"] = (_PS["saw"] | cand).clone()
            aa = along.abs()
            upd = cand & (aa < _PS["best"])
            _PS["best"] = _t.where(upd, aa, _PS["best"]).clone()
            _PS["dmin"] = _t.where(upd, d, _PS["dmin"]).clone()
            _PS["smin"] = _t.where(upd, s, _PS["smin"]).clone()
            mupd = cand & (dist < _PS["mindist"])
            _PS["mindist"] = _t.where(mupd, dist, _PS["mindist"]).clone()
        for i in range(_PS["ntraj"]):
            _PS["traj"][i].append([round(float(rp[i, 0]), 3), round(float(rp[i, 1]), 3),
                                   round(float(op[i, 0]), 3), round(float(op[i, 1]), 3), bool(active[i])])
def _ps_crossed(i):
    return bool(_PS["saw"][i]) and float(_PS["best"][i]) <= 1.0
def _ps_label_d(i, ok):
    if not ok: return "failed"
    if not _ps_crossed(i): return "no_cross"
    return "behind" if float(_PS["dmin"][i]) > 0.0 else "front"
def _ps_label_s(i, ok):
    if not ok: return "failed"
    if not _ps_crossed(i): return "no_cross"
    return "front" if float(_PS["smin"][i]) > 0.0 else "behind"
def _ps_finalize(raw_env, done_mask):
    if not _PS.get("on") or done_mask is None: return
    import torch as _t
    def _flat(name):
        v = getattr(raw_env, name, None)
        return None if v is None else v.bool().flatten()
    rg = _flat("_last_reached_goal"); col = _flat("_last_collision"); fall = _flat("_last_fall_down")
    with _t.inference_mode(False):
        dm = done_mask.bool().flatten()
        if dm.numel() != _PS["n"]: return
        for i in _t.nonzero(dm, as_tuple=False).flatten().tolist():
            ok = True
            if rg is not None:
                ok = bool(rg[i]) and not (col is not None and bool(col[i])) and not (fall is not None and bool(fall[i]))
            lab = _ps_label_d(i, ok); labs = _ps_label_s(i, ok)
            _PS["counts"][lab] += 1
            _PS["counts_s"][labs] += 1
            if ok and _ps_crossed(i):
                md = float(_PS["mindist"][i])
                if md < 1.0e8:
                    _PS["msum"] += md; _PS["msqsum"] += md * md; _PS["mcnt"] += 1
            if i < _PS["ntraj"]:
                if len(_PS["samples"]) < _PS["sample_cap"]:
                    _PS["samples"].append({"label_d": lab, "label_s": labs, "success": ok,
                        "d_at_cross": round(float(_PS["dmin"][i]), 4),
                        "s_at_cross": round(float(_PS["smin"][i]), 4),
                        "min_dist": round(float(_PS["mindist"][i]), 4),
                        "min_along": round(float(_PS["best"][i]), 3),
                        "traj": _PS["traj"][i]})
                _PS["traj"][i] = []
            _PS["best"][i] = float("inf"); _PS["dmin"][i] = 0.0; _PS["smin"][i] = 0.0
            _PS["mindist"][i] = float("inf"); _PS["saw"][i] = False
def _ps_write():
    if not _PS.get("on"): return
    import json as _j, math as _m
    from pathlib import Path as _P
    c = _PS["counts"]; cs = _PS["counts_s"]
    fb = c["front"] + c["behind"]; fbs = cs["front"] + cs["behind"]
    mcnt = _PS["mcnt"]; mmean = (_PS["msum"]/mcnt) if mcnt else None
    mstd = (_m.sqrt(max(0.0, _PS["msqsum"]/mcnt - mmean*mmean)) if mmean is not None else None)
    out = {"counts": c, "counts_d": c, "counts_s": cs,
           "behind_fraction_d": (c["behind"]/fb if fb else None),
           "behind_fraction_s": (cs["behind"]/fbs if fbs else None),
           "min_dist_mean_success": (round(mmean, 4) if mmean is not None else None),
           "min_dist_std_success": (round(mstd, 4) if mstd is not None else None),
           "n_success_crosses": fb, "n_margin_samples": mcnt,
           "sample_trajectories": _PS["samples"]}
    _P(_PS["path"]).parent.mkdir(parents=True, exist_ok=True)
    _P(_PS["path"]).write_text(_j.dumps(out, indent=2))
    print("[HiSAF][PassingSide] d=" + str(c) + " s=" + str(cs) +
          " margin_mean=" + (str(round(mmean, 3)) if mmean is not None else "None") + " -> " + _PS["path"])
# ==== end passing-side recorder ====

class _HisafRolloutProbe:
    """Read-only rollout prediction probe (enable with HISAF_PROBE_ROLLOUT=1).

    Each policy step captures the model's K-step future BEV predictions P (raw,
    unsupervised logits) plus the current newest BEV frame C. As real frames F
    arrive at t+1..t+K, per-sample Pearson correlations are accumulated:
      r(C,F)   persistence baseline (how static the world is over k steps)
      r(P,F)   raw prediction-vs-reality correlation
      r(P,F|C) partial correlation: prediction skill BEYOND persistence
    Pairs whose horizon crosses an episode reset are invalidated via done masks.
    Zero impact when the env var is unset or the model has no rollout output.
    """

    def __init__(self, model):
        self.enabled = False
        self.model = model
        self.num_cells = int(getattr(model, "num_cells", 0) or 0)
        self.horizon = 0
        self.stride = max(1, int(os.environ.get("HISAF_PROBE_STRIDE", "1")))
        self.pending = []
        self.stats = None
        self.warned = False
        self._dump_dir = os.environ.get("HISAF_PROBE_DUMP_DIR", "")
        self._dump_n = int(os.environ.get("HISAF_PROBE_DUMP_N", "24"))
        self._dump_warmup = int(os.environ.get("HISAF_PROBE_DUMP_WARMUP", "150"))
        self._dump_every = max(1, int(os.environ.get("HISAF_PROBE_DUMP_EVERY", "20")))
        self._dump_step = 0
        self._dump_saved = 0
        self._decouple = os.environ.get("HISAF_PROBE_EGO_DECOUPLE", "0") == "1"
        self._expect_obs = int(os.environ.get("HISAF_PROBE_EXPECT_OBS", "12329"))
        self._xmin = float(os.environ.get("HISAF_BEV_XMIN", "-2.0"))
        self._xmax = float(os.environ.get("HISAF_BEV_XMAX", "2.0"))
        self._ymin = float(os.environ.get("HISAF_BEV_YMIN", "-2.0"))
        self._ymax = float(os.environ.get("HISAF_BEV_YMAX", "2.0"))
        self._grid_pts = None
        self._min_mask_cells = int(os.environ.get("HISAF_PROBE_MIN_MASK_CELLS", "64"))
        self._pose_warned = False
        self._pose_off = int(os.environ.get("HISAF_PROBE_POSE_OFFSET", "-3"))
        self._apply_sigmoid = os.environ.get("HISAF_PROBE_APPLY_SIGMOID", "0") == "1"
        self._pred_from_tail = os.environ.get("HISAF_PROBE_PRED_FROM_TAIL", "0") == "1"

    def try_enable(self):
        if os.environ.get("HISAF_PROBE_ROLLOUT", "0") != "1":
            return False
        if self.model is None or self.num_cells <= 0:
            print("[HiSAF][Probe] no model/num_cells; probe disabled")
            return False
        self.enabled = True
        print(f"[HiSAF][Probe] rollout prediction probe ENABLED (num_cells={self.num_cells}, stride={self.stride}: pred k <-> t+{self.stride}*k, ego_decouple={self._decouple})")
        return True

    def _frame_from_obs(self, obs):
        if not torch.is_tensor(obs):
            return None
        o = obs
        if o.ndim == 1:
            o = o.unsqueeze(0)
        elif o.ndim > 2:
            o = o.reshape(o.shape[0], -1)
        if o.shape[-1] < self.num_cells:
            return None
        return o[:, : self.num_cells].to(torch.float32)

    def _pose_from_obs(self, obs):
        """Raw [x, y, yaw] tail from Pose-task observations (else None)."""
        if not self._decouple:
            return None
        o = obs
        if not torch.is_tensor(o):
            return None
        if o.ndim == 1:
            o = o.unsqueeze(0)
        elif o.ndim > 2:
            o = o.reshape(o.shape[0], -1)
        if not int(o.shape[-1]) == self._expect_obs:
            if not self._pose_warned:
                print(f"[HiSAF][Probe] ego-decouple needs Pose task obs={self._expect_obs}, got {int(o.shape[-1])}; falling back to raw-frame compare")
                self._pose_warned = True
            return None
        off = self._pose_off
        if off < 0:
            off = int(o.shape[-1]) + off
        return o[:, off : off + 3].to(torch.float32)

    def _probe_warp(self, f_flat, pose_t, pose_u):
        """Warp future ego-frame BEV into the CURRENT frame (mirrors train_bevsup)."""
        B, n_cells = int(f_flat.shape[0]), int(f_flat.shape[1])
        G = int(round(float(n_cells) ** 0.5))
        if not G * G == n_cells:
            return f_flat, torch.ones_like(f_flat)
        cache = self._grid_pts
        if cache is None or (not int(cache.shape[0]) == n_cells) or (not cache.device == f_flat.device):
            xs = torch.linspace(self._xmin, self._xmax, G, device=f_flat.device)
            ys = torch.linspace(self._ymin, self._ymax, G, device=f_flat.device)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self._grid_pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        p = self._grid_pts
        th_t = pose_t[:, 2]
        th_u = pose_u[:, 2]
        a = th_t - th_u
        ca = torch.cos(a).unsqueeze(1)
        sa = torch.sin(a).unsqueeze(1)
        cu = torch.cos(th_u)
        su = torch.sin(th_u)
        dx = pose_t[:, 0] - pose_u[:, 0]
        dy = pose_t[:, 1] - pose_u[:, 1]
        tx = (cu * dx + su * dy).unsqueeze(1)
        ty = (-su * dx + cu * dy).unsqueeze(1)
        px = p[:, 0].unsqueeze(0)
        py = p[:, 1].unsqueeze(0)
        qx = ca * px - sa * py + tx
        qy = sa * px + ca * py + ty
        sx = max(self._xmax - self._xmin, 1.0e-6)
        sy = max(self._ymax - self._ymin, 1.0e-6)
        qxn = 2.0 * (qx - self._xmin) / sx - 1.0
        qyn = 2.0 * (qy - self._ymin) / sy - 1.0
        in_window = ((qxn.abs() <= 1.0) & (qyn.abs() <= 1.0)).to(f_flat.dtype)
        grid = torch.stack([qxn, qyn], dim=-1).reshape(B, G, G, 2)
        img = f_flat.reshape(B, 1, G, G)
        warped = torch.nn.functional.grid_sample(
            img, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return warped.reshape(B, n_cells), in_window

    @staticmethod
    def _rowcorr_masked(a, b, w, eps=1.0e-6):
        ws = w.sum(dim=1, keepdim=True).clamp_min(1.0)
        am = a - (a * w).sum(dim=1, keepdim=True) / ws
        bm = b - (b * w).sum(dim=1, keepdim=True) / ws
        am = am * w
        bm = bm * w
        asd = am.pow(2).sum(dim=1).sqrt()
        bsd = bm.pow(2).sum(dim=1).sqrt()
        ok = (asd > eps) & (bsd > eps) & (w.sum(dim=1) > 0)
        r = (am * bm).sum(dim=1) / (asd * bsd).clamp_min(eps)
        return r, ok

    def capture(self, obs):
        if not self.enabled:
            return
        pred = getattr(self.model, "_last_future_frame_logits", None)
        if self._pred_from_tail and torch.is_tensor(obs):
            o = obs if obs.ndim == 2 else obs.reshape(obs.shape[0], -1)
            if int(o.shape[-1]) >= self.num_cells * 5 + 3:
                pred = o[:, -self.num_cells * 5 :].reshape(o.shape[0], 5, self.num_cells).to(torch.float32)
        if pred is None:
            if not self.warned:
                print("[HiSAF][Probe] _last_future_frame_logits is None (rollout disabled?); probe idle")
                self.warned = True
            return
        base = self._frame_from_obs(obs)
        if base is None:
            return
        pred = pred.detach().to(torch.float32)
        if pred.ndim != 3 or pred.shape[-1] != self.num_cells:
            return
        if self.stats is None:
            self.horizon = int(pred.shape[1])
            self.stats = {k: {"n": 0.0, "rcf": 0.0, "rpf": 0.0, "rpc": 0.0, "rp": 0.0} for k in range(1, self.horizon + 1)}
        b = base.shape[0]
        rec = {
            "pred": torch.sigmoid(pred.clone()) if self._apply_sigmoid else pred.clone(),
            "base": base.clone(),
            "valid": torch.ones(b, dtype=torch.bool, device=base.device),
            "age": 0,
        }
        rec["pose0"] = self._pose_from_obs(obs)
        rec["tailT"] = None
        if torch.is_tensor(obs):
            _ot = obs if obs.ndim == 2 else obs.reshape(obs.shape[0], -1)
            if int(_ot.shape[-1]) >= self.num_cells * 5 + 3:
                rec["tailT"] = _ot[:, -self.num_cells * 5 :].detach().to(torch.float32)
        self._dump_step += 1
        if (self._dump_dir and self._dump_saved < self._dump_n
                and self._dump_step > self._dump_warmup
                and (self._dump_step % self._dump_every) == 0):
            rec["truth"] = [None] * self.horizon
            rec["tvalid"] = [None] * self.horizon
            rec["tpose"] = [None] * self.horizon
        self.pending.append(rec)

    @staticmethod
    def _rowcorr(a, b, eps=1.0e-6):
        am = a - a.mean(dim=1, keepdim=True)
        bm = b - b.mean(dim=1, keepdim=True)
        asd = am.pow(2).sum(dim=1).sqrt()
        bsd = bm.pow(2).sum(dim=1).sqrt()
        ok = (asd > eps) & (bsd > eps)
        r = (am * bm).sum(dim=1) / (asd * bsd).clamp_min(eps)
        return r, ok

    def update(self, new_obs, done_mask):
        if not self.enabled or not self.pending:
            return
        f_new = self._frame_from_obs(new_obs)
        if f_new is None:
            return
        p_new = self._pose_from_obs(new_obs)
        b = f_new.shape[0]
        if done_mask is None or (not torch.is_tensor(done_mask)) or done_mask.numel() != b:
            done = torch.zeros(b, dtype=torch.bool, device=f_new.device)
        else:
            done = done_mask.to(device=f_new.device).bool()
        keep = []
        for rec in self.pending:
            rec["age"] += 1
            k, _rem = divmod(rec["age"], self.stride)
            use = rec["valid"] & (~done)
            if _rem == 0 and 1 <= k <= self.horizon and "truth" in rec:
                rec["truth"][k - 1] = f_new.detach().clone()
                rec["tvalid"][k - 1] = use.clone()
                if "tpose" in rec:
                    rec["tpose"][k - 1] = None if p_new is None else p_new.detach().clone()
            if _rem == 0 and 1 <= k <= self.horizon and bool(use.any()):
                idx = use.nonzero(as_tuple=False).squeeze(-1)
                p_k = rec["pred"][idx, k - 1, :]
                c_0 = rec["base"][idx]
                f_k = f_new[idx]
                pose0 = rec.get("pose0", None)
                if self._decouple and pose0 is not None and p_new is not None:
                    f_k, w_k = self._probe_warp(f_k, pose0[idx], p_new[idx])
                    w_ok = (w_k.sum(dim=1, keepdim=True) >= float(self._min_mask_cells)).to(w_k.dtype)
                    w_k = w_k * w_ok
                    rpf, ok1 = self._rowcorr_masked(p_k, f_k, w_k)
                    rcf, ok2 = self._rowcorr_masked(c_0, f_k, w_k)
                    rpc, ok3 = self._rowcorr_masked(p_k, c_0, w_k)
                else:
                    rpf, ok1 = self._rowcorr(p_k, f_k)
                    rcf, ok2 = self._rowcorr(c_0, f_k)
                    rpc, ok3 = self._rowcorr(p_k, c_0)
                ok = ok1 & ok2 & ok3
                if bool(ok.any()):
                    rpf = rpf[ok]; rcf = rcf[ok]; rpc = rpc[ok]
                    den = ((1.0 - rpc.pow(2)).clamp_min(1.0e-6) * (1.0 - rcf.pow(2)).clamp_min(1.0e-6)).sqrt()
                    rpart = (rpf - rpc * rcf) / den
                    st = self.stats[k]
                    st["n"] += float(ok.sum().item())
                    st["rcf"] += float(rcf.sum().item())
                    st["rpf"] += float(rpf.sum().item())
                    st["rpc"] += float(rpc.sum().item())
                    st["rp"] += float(rpart.sum().item())
            rec["valid"] = rec["valid"] & (~done)
            if rec["age"] >= self.horizon * self.stride and "truth" in rec:
                self._finalize_dump(rec)
            if rec["age"] < self.horizon * self.stride and bool(rec["valid"].any()):
                keep.append(rec)
        self.pending = keep

    def _finalize_dump(self, rec):
        if not self._dump_dir or self._dump_saved >= self._dump_n:
            return
        if any(t is None for t in rec["truth"]):
            return
        try:
            import numpy as _np
            os.makedirs(self._dump_dir, exist_ok=True)
            b = rec["base"].shape[0]
            ok_env = rec["tvalid"][0].clone()
            for tv in rec["tvalid"][1:]:
                ok_env &= tv
            for e in range(b):
                if self._dump_saved >= self._dump_n:
                    break
                if not bool(ok_env[e]):
                    continue
                c_np = rec["base"][e].detach().cpu().numpy()
                f_np = _np.stack([t[e].detach().cpu().numpy() for t in rec["truth"]], axis=0)
                if c_np.std() < 1.0e-4 or f_np.std() < 1.0e-4:
                    continue
                # Motion gate: skip near-static scenes (dump should show the
                # world model predicting CHANGE, not copying stillness).
                _ca = c_np - c_np.mean()
                _fa = f_np[-1] - f_np[-1].mean()
                _cf = float((_ca * _fa).mean() / max(c_np.std() * f_np[-1].std(), 1.0e-8))
                if _cf > 0.90:
                    continue
                p_np = rec["pred"][e].detach().cpu().numpy()
                extra = {}
                tailT = rec.get("tailT", None)
                if tailT is not None and self.horizon * self.num_cells == int(tailT.shape[-1]):
                    extra["T"] = tailT[e].detach().cpu().numpy().reshape(self.horizon, self.num_cells)
                pose0 = rec.get("pose0", None)
                tpose = rec.get("tpose", None)
                if pose0 is not None and tpose is not None and all(t is not None for t in tpose):
                    extra["pose0"] = pose0[e].detach().cpu().numpy()
                    extra["poseF"] = _np.stack([t[e].detach().cpu().numpy() for t in tpose], axis=0)
                scn = os.environ.get("HISAF_EVAL_SCENARIO", "x")
                path = os.path.join(self._dump_dir, f"sample_{self._dump_saved:03d}_scn{scn}.npz")
                _np.savez_compressed(path, C=c_np, P=p_np, F=f_np, stride=self.stride, **extra)
                self._dump_saved += 1
        except Exception as exc:
            if not self.warned:
                print(f"[HiSAF][Probe] dump failed: {exc}")
                self.warned = True

    def report(self, out_json_path):
        if not self.enabled or self.stats is None:
            return None
        rows = {}
        print("")
        print("[HiSAF][Probe] rollout prediction vs reality (mean per-sample Pearson r):")
        print(f"{'k':>3} {'n':>9} {'r(C,F)':>9} {'r(P,F)':>9} {'r(P,C)':>9} {'r(P,F|C)':>10}")
        for k in range(1, self.horizon + 1):
            st = self.stats[k]
            n = max(st["n"], 1.0)
            row = {
                "n": st["n"],
                "r_CF": st["rcf"] / n,
                "r_PF": st["rpf"] / n,
                "r_PC": st["rpc"] / n,
                "r_partial": st["rp"] / n,
            }
            rows[str(k)] = row
            print(f"{k:>3} {int(st['n']):>9} {row['r_CF']:>9.4f} {row['r_PF']:>9.4f} {row['r_PC']:>9.4f} {row['r_partial']:>10.4f}")
        try:
            with open(out_json_path, "w") as fh:
                json.dump(rows, fh, indent=2)
            print(f"[HiSAF][Probe] wrote {out_json_path}")
            if self._dump_dir:
                print(f"[HiSAF][Probe] dumped {self._dump_saved} samples to {self._dump_dir}")
        except Exception as exc:
            print(f"[HiSAF][Probe] write failed: {exc}")
        return rows


@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, experiment_cfg: dict):
    _hisaf_eval_policy = (os.environ.get("HISAF_EVAL_POLICY", "model").strip().lower() or "model")
    _hisaf_action_delay = int((os.environ.get("HISAF_EVAL_ACTION_DELAY", "0").strip() or "0"))
    if _hisaf_action_delay < 0:
        raise ValueError(f"HISAF_EVAL_ACTION_DELAY must be >= 0, got {_hisaf_action_delay}")

    checkpoint = Path(args_cli.checkpoint).expanduser().resolve()
    if _hisaf_eval_policy == "model" and not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    experiment_cfg["seed"] = args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
    env_cfg.seed = experiment_cfg["seed"]

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    _apply_hisaf_temporal_env_overrides(env_cfg)

    if _hisaf_eval_policy == "model":
        log_dir = checkpoint.parent.parent
    else:
        log_dir = Path(args_cli.output_json).expanduser().resolve().parent
    env_cfg.log_dir = str(log_dir)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    raw_env = env.unwrapped

    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)

    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

    _probe_model = None
    _agent = None
    _hisaf_baseline_policy = None
    if _hisaf_eval_policy == "model":
        _install_hisaf_registry_runner_patch()
        runner = Runner(env, experiment_cfg)

        print(f"[HiSAF][Eval] Loading checkpoint: {checkpoint}")
        runner.agent.load(str(checkpoint))
        runner.agent.set_running_mode("eval")
        _agent = runner.agent

        try:
            _pm = getattr(_agent, "models", None)
            if isinstance(_pm, dict):
                _probe_model = _pm.get("policy")
            if _probe_model is None:
                _probe_model = getattr(_agent, "policy", None)
        except Exception:
            _probe_model = None
    else:
        runner = None
        _hisaf_baseline_policy = _hisaf_make_baseline_policy(_hisaf_eval_policy, raw_env)
        print(f"[HiSAF][Eval] policy override ENABLED: HISAF_EVAL_POLICY={_hisaf_eval_policy} (skrl runner and checkpoint skipped)")
    rollout_probe = _HisafRolloutProbe(_probe_model)
    rollout_probe.try_enable()

    obs, _ = env.reset()
    _ps_init(raw_env)

    action_hold = max(1, int(args_cli.action_hold))
    cached_actions: Any | None = None
    policy_query_count = 0

    reward_sum = 0.0
    reward_numel = 0
    terminated_sum = 0.0
    truncated_sum = 0.0

    # Direct eval counters. Do not rely on raw_env.hisaf_* counters here because
    # training metrics code may reset them at rollout boundaries.
    eval_done_count = 0.0
    eval_success_count = 0.0
    eval_goal_reach_success_count = 0.0
    eval_collision_count = 0.0
    eval_out_of_road_count = 0.0
    eval_termination_out_of_road_count = 0.0
    eval_fall_count = 0.0
    eval_timeout_count = 0.0
    eval_success_out_of_road_count = 0.0
    eval_road_offset_ratio_done_sum = 0.0
    eval_road_offset_done_count = 0.0
    eval_road_offset_gt_5pct_count = 0.0
    eval_road_offset_gt_10pct_count = 0.0
    eval_road_offset_gt_15pct_count = 0.0

    _figcam = os.environ.get("HISAF_FIGURE_CAM", "0") == "1"
    _figcam_n = int(os.environ.get("HISAF_FIGURE_CAM_N", "6"))
    _figcam_out = os.environ.get("HISAF_FIGURE_CAM_OUT", "outputs/v6_eval/figure_shots")
    _figcam_cool = int(os.environ.get("HISAF_FIGURE_CAM_COOLDOWN", "60"))
    _figcam_trig_d = float(os.environ.get("HISAF_FIGURE_CAM_TRIGGER_DIST", "0"))  # >0: shoot only when robot-obstacle dist <= this (m)
    _figcam_state = {"done": 0, "active": None, "last": -1000000000}
    _figcam_pev = int(os.environ.get("HISAF_FIGURE_CAM_PHOTO_EVERY", "10"))   # steps between photos
    _figcam_pn = int(os.environ.get("HISAF_FIGURE_CAM_PHOTO_N", "6"))         # photos per shot
    _figcam_amode = os.environ.get("HISAF_FIGURE_CAM_ARROWS_MODE", "late" if os.environ.get("HISAF_FIGURE_CAM_ARROWS_LATE", "0") == "1" else "always")  # always | late | first
    if _figcam:
        os.makedirs(_figcam_out, exist_ok=True)
        print(f"[HiSAF][FigCam] figure camera hook ENABLED -> {_figcam_out}")

    _hisaf_velprobe = os.environ.get("HISAF_VELPROBE", "0") == "1"
    _velprobe_H = []
    _velprobe_V = []
    _velprobe_P = []
    _velprobe_A = []
    _velprobe_warned = False
    if _hisaf_velprobe:
        print("[HiSAF][VelProbe] hidden-state velocity decodability dump ENABLED")

    _fc_probe = None
    _fc_probe_on = os.environ.get("HISAF_FORECAST_PROBE", "0") == "1"
    _ext_mode = os.environ.get("HISAF_EXT_MAPS", "gt").strip().lower()
    _ext_builder = None
    _hisaf_oracle_hook = os.environ.get("HISAF_EVAL_ORACLE_HOOK", "0") == "1"
    # Oracle tail geometry, derived from the task instead of hard-coded. The old
    # literals (5120 / 5 / 1024 / 5123) silently assumed K=5 on a 32x32 grid; on
    # a 48x48 task they would slice the WRONG span of the observation and hand
    # the model a mis-shaped external map without raising anything, quietly
    # invalidating the token-pricing experiment.
    _oracle_k = int(getattr(env_cfg, "radar_bev_oracle_k", 5))
    _oracle_cells = int(getattr(env_cfg, "radar_bev_grid_size", 32)) ** 2
    _oracle_dim = _oracle_k * _oracle_cells
    # +3 for the pose tail that sits between the waypoint and the oracle maps
    _oracle_min_obs = _oracle_dim + 3
    if _hisaf_oracle_hook:
        print(
            "[HiSAF][Eval] oracle token hook ENABLED (raw obs tail -> model._hisaf_external_maps)"
            + f" k={_oracle_k} cells={_oracle_cells} tail_dim={_oracle_dim}"
        )

    _ep_steps = torch.zeros(int(raw_env.num_envs), dtype=torch.long, device=raw_env.device)  # steps since reset
    eval_done_steps_sum = 0.0
    eval_success_steps_sum = 0.0
    _ra_filter = None
    _ra_path = os.environ.get("HISAF_EVAL_RA_FILTER", "").strip()
    if _ra_path and _hisaf_eval_policy == "model":
        from hisaf.baselines.ra_filter import RAFilter
        _ra_eps_env = os.environ.get("HISAF_RA_EPS", "").strip()
        _ra_filter = RAFilter(_ra_path, raw_env, eps=(float(_ra_eps_env) if _ra_eps_env else None))
        print(f"[HiSAF][Eval] RA safety filter ENABLED: {_ra_path} eps={_ra_filter.eps} sectors={_ra_filter.sectors}")
    _delay_fifo = None
    _env_dt_ms = float(getattr(raw_env.cfg.sim, "dt", 0.005)) * float(getattr(raw_env.cfg, "decimation", 4)) * 1000.0
    if _hisaf_action_delay > 0:
        _delay_fifo = _HisafActionDelayFifo(
            delay=_hisaf_action_delay,
            num_envs=int(raw_env.num_envs),
            device=raw_env.device,
            neutral=_hisaf_fixed_logits(1, raw_env.device, 1, 1, 1)[0],  # STOP: zero vx / zero vy / zero wz
        )
        print(
            f"[HiSAF][Eval] action delay ENABLED d={_hisaf_action_delay} ({_env_dt_ms * _hisaf_action_delay:.0f} ms)"
            " | decision every step, execute d-step-old action | warm-up = STOP logits | per-env FIFO re-warmed on reset"
        )
        if action_hold > 1:
            print(f"[HiSAF][Eval][WARN] action delay combined with action_hold={action_hold} (non-pipelined emulation)")

    start_time = time.time()

    for step in range(int(args_cli.steps)):
        with torch.inference_mode():
            if cached_actions is None or (step % action_hold) == 0:
                if (not _ext_mode == "gt") and torch.is_tensor(obs) and obs.ndim == 2:
                    _pol_x = getattr(_agent, "policy", None)
                    if _pol_x is not None and hasattr(_pol_x, "_v61_advect"):
                        if _ext_builder is None:
                            from hisaf.learning.forecast_probe import ForecastProbe
                            _ext_builder = ForecastProbe(
                                _pol_x, _oracle_k, int(os.environ.get("HISAF_ROLLOUT_INTERVAL_STEPS", "10")),
                                _oracle_cells,
                                (float(env_cfg.radar_bev_x_min), float(env_cfg.radar_bev_x_max),
                                 float(env_cfg.radar_bev_y_min), float(env_cfg.radar_bev_y_max)),
                                obs.device, max_envs=int(obs.shape[0]))
                            print(f"[HiSAF][Eval] external maps = {_ext_mode.upper()} injected into the frozen policy")
                        if _ext_mode == "persist":
                            _pol_x._hisaf_external_maps = _ext_builder.persist_maps(obs).detach()
                        elif _ext_mode == "cv":
                            _yawx = yaw_from_quat_xyzw(raw_env.robot.data.root_quat_w.torch)
                            _posex = torch.stack([raw_env.robot.data.root_pos_w.torch[:, 0],
                                                  raw_env.robot.data.root_pos_w.torch[:, 1], _yawx], dim=-1)
                            _pol_x._hisaf_external_maps = _ext_builder.cv_maps(obs, _posex).detach()
                if _hisaf_oracle_hook and _ext_mode == "gt" and torch.is_tensor(obs) and obs.ndim == 2 and int(obs.shape[-1]) >= _oracle_min_obs:
                    _pol = getattr(_agent, "policy", None)
                    if _pol is not None:
                        _pol_cells = int(getattr(_pol, "num_cells", 0) or 0)
                        if _pol_cells > 0 and not _pol_cells == _oracle_cells:
                            raise RuntimeError(
                                "[HiSAF][Eval] oracle hook geometry mismatch: task cells "
                                f"{_oracle_cells} vs model num_cells {_pol_cells}. "
                                "HISAF_MODEL_GRID_SIZE and radar_bev_grid_size disagree."
                            )
                        _pol._hisaf_external_maps = (
                            obs[:, -_oracle_dim:].reshape(obs.shape[0], _oracle_k, _oracle_cells).detach()
                        )
                if _agent is not None:
                    outputs = _agent.act(obs, timestep=0, timesteps=0)
                    if hasattr(env, "possible_agents"):
                        actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in env.possible_agents}
                    else:
                        actions = outputs[-1].get("mean_actions", outputs[0])
                    if _ra_filter is not None and torch.is_tensor(actions) and torch.is_tensor(obs):
                        actions = _ra_filter(obs, actions)
                else:
                    actions = _hisaf_baseline_policy(obs)
                cached_actions = _clone_actions_for_hold(actions)
                policy_query_count += 1
                rollout_probe.capture(obs)
                if _fc_probe_on and torch.is_tensor(obs) and obs.ndim == 2:
                    _pol_fc = getattr(_agent, "policy", None)
                    if _pol_fc is not None and hasattr(_pol_fc, "_v61_advect"):
                        if _fc_probe is None:
                            from hisaf.learning.forecast_probe import ForecastProbe
                            _fc_itv = int(os.environ.get("HISAF_ROLLOUT_INTERVAL_STEPS", "10"))
                            _fc_probe = ForecastProbe(
                                _pol_fc, _oracle_k, _fc_itv, _oracle_cells,
                                (float(env_cfg.radar_bev_x_min), float(env_cfg.radar_bev_x_max),
                                 float(env_cfg.radar_bev_y_min), float(env_cfg.radar_bev_y_max)),
                                obs.device, max_envs=int(os.environ.get("HISAF_FORECAST_PROBE_ENVS", "128")))
                            print(f"[HiSAF][Forecast] probe ENABLED k={_oracle_k} interval={_fc_itv} "
                                  f"cells={_oracle_cells} envs={_fc_probe.max_envs}")
                        _yaw = yaw_from_quat_xyzw(raw_env.robot.data.root_quat_w.torch)
                        _pose = torch.stack([raw_env.robot.data.root_pos_w.torch[:, 0],
                                             raw_env.robot.data.root_pos_w.torch[:, 1], _yaw], dim=-1)
                        _fc_probe.step(step, obs, _pose, getattr(_pol_fc, "_hisaf_external_maps", None))
                _fig_dist_ok = True
                if _figcam and _figcam_trig_d > 0.0:
                    _u2d = raw_env.unwrapped if hasattr(raw_env, "unwrapped") else raw_env
                    _opw = getattr(_u2d, "obstacle_pos_w", None)
                    if _opw is not None:
                        _fig_dist_ok = float(torch.norm(_opw[0, :2] - _u2d.robot.data.root_pos_w.torch[0, :2])) <= _figcam_trig_d
                if _figcam and _fig_dist_ok and _figcam_state["done"] < _figcam_n and _figcam_state["active"] is None and (step - _figcam_state["last"]) >= _figcam_cool:
                    _u2 = raw_env.unwrapped if hasattr(raw_env, "unwrapped") else raw_env
                    _cam = getattr(_u2, "topdown_camera", None)
                    if _cam is not None and torch.is_tensor(obs):
                        import math as _m
                        _rp = _u2.robot.data.root_pos_w.torch[0]
                        _yq = float(_u2._get_yaw_from_quat_xyzw(_u2.robot.data.root_quat_w.torch)[0])
                        _cy = _m.cos(_yq / 2.0); _sy = _m.sin(_yq / 2.0)
                        if os.environ.get("HISAF_FIGURE_CAM_VIEW", "topdown") == "oblique":
                            # right-side oblique view: camera at body-frame (0, -4.5, 3.2), looking at the robot (pitch ~35 deg)
                            _dy, _dz = -6.5, 5.5
                            _op = getattr(_u2, "obstacle_pos_w", None)
                            _mx = 0.5 * (float(_rp[0]) + float(_op[0, 0])) if _op is not None else float(_rp[0])
                            _my = 0.5 * (float(_rp[1]) + float(_op[0, 1])) if _op is not None else float(_rp[1])
                            _pos = torch.tensor([[_mx, _my + _dy, _dz]], device=_u2.device)  # world-aligned, centred on robot-obstacle midpoint
                            if _figcam_amode in ("late", "first"):
                                for _an in ("_fig_robot_arrow", "_fig_obs_arrow"):
                                    _mk = getattr(_u2, _an, None)
                                    if _mk is not None:
                                        _mk.set_visibility(_figcam_amode == "first")   # late: first photo without arrows; first: with arrows
                            _a = _m.pi / 2.0; _b = _m.atan2(_dz, -_dy)  # fixed heading: look along +y, image x = world x
                            _ca = _m.cos(_a / 2.0); _sa = _m.sin(_a / 2.0); _cb = _m.cos(_b / 2.0); _sb = _m.sin(_b / 2.0)
                            # Isaac Lab 3.0 quaternions are (x, y, z, w); 2.x used (w, x, y, z)
                            _quat = torch.tensor([[-_sa * _sb, _ca * _sb, _sa * _cb, _ca * _cb]], device=_u2.device)
                        else:
                            _cp = _m.cos(_m.pi / 4.0); _sp = _m.sin(_m.pi / 4.0)
                            _pos = torch.tensor([[float(_rp[0]), float(_rp[1]), 6.0]], device=_u2.device)
                            # Isaac Lab 3.0 quaternions are (x, y, z, w); 2.x used (w, x, y, z)
                            _quat = torch.tensor([[-_sy * _sp, _cy * _sp, _sy * _cp, _cy * _cp]], device=_u2.device)
                        _cam.set_world_poses(_pos, _quat, convention="world")
                        _o3 = obs if obs.ndim == 2 else obs.reshape(obs.shape[0], -1)
                        _pol3 = getattr(_agent, "policy", None)
                        _act0 = {"t0": step, "j": 0, "photos": [],
                                 "C": _o3[0, : rollout_probe.num_cells].detach().float().cpu().numpy().copy(),
                                 "T": None, "P": None, "FLOW": None, "ALPHA": None,
                                 "pose": [float(_rp[0]), float(_rp[1]), _yq]}
                        if int(_o3.shape[-1]) >= rollout_probe.num_cells * 5 + 3:
                            _act0["T"] = _o3[0, -rollout_probe.num_cells * 5 :].detach().float().cpu().numpy().copy()
                        if _pol3 is not None:
                            for _an, _kn in (("_last_future_frame_pred", "P"), ("_last_flow_fields", "FLOW"), ("_last_alpha_maps", "ALPHA")):
                                _tv = getattr(_pol3, _an, None)
                                if _tv is not None:
                                    _act0[_kn] = _tv[0].detach().float().cpu().numpy().copy()
                        _figcam_state["active"] = _act0
                if _hisaf_velprobe:
                    try:
                        _u = raw_env.unwrapped if hasattr(raw_env, "unwrapped") else raw_env
                        _pol2 = getattr(_agent, "policy", None)
                        _h = getattr(_pol2, "_last_current_obs_hidden", None) if _pol2 is not None else None
                        if _h is not None:
                            _yaw2 = _u._get_yaw_from_quat_xyzw(_u.robot.data.root_quat_w.torch)
                            _c2 = torch.cos(_yaw2)
                            _s2 = torch.sin(_yaw2)
                            _vw = _u.obstacle_vel_w[:, :2]
                            _vb = torch.stack([_c2 * _vw[:, 0] + _s2 * _vw[:, 1], -_s2 * _vw[:, 0] + _c2 * _vw[:, 1]], dim=-1)
                            _rw = _u.obstacle_pos_w[:, :2] - _u.robot.data.root_pos_w.torch[:, :2]
                            _pb = torch.stack([_c2 * _rw[:, 0] + _s2 * _rw[:, 1], -_s2 * _rw[:, 0] + _c2 * _rw[:, 1]], dim=-1)
                            _velprobe_H.append(_h.detach().float().cpu())
                            _velprobe_V.append(_vb.detach().float().cpu())
                            _velprobe_P.append(_pb.detach().float().cpu())
                            _velprobe_A.append(_u.obstacle_active.detach().cpu())
                    except Exception as _ve:
                        if not _velprobe_warned:
                            print(f"[HiSAF][VelProbe] collect failed: {_ve}")
                            _velprobe_warned = True
            else:
                actions = _clone_actions_for_hold(cached_actions)

            if _delay_fifo is not None:
                actions = _delay_fifo.push_pop(actions)

            obs, rewards, terminated, truncated, infos = env.step(actions)
            _ep_steps += 1
            _ps_step(raw_env)

        reward_sum += _tensor_sum(rewards)
        reward_numel += _tensor_numel(rewards)
        terminated_sum += _tensor_sum(terminated)
        truncated_sum += _tensor_sum(truncated)

        terminated_mask = _tensor_bool_flat(terminated)
        truncated_mask = _tensor_bool_flat(truncated)

        if terminated_mask.numel() == 0 and truncated_mask.numel() == 0:
            done_mask = torch.zeros(0, dtype=torch.bool)
        elif terminated_mask.numel() == 0:
            done_mask = truncated_mask
        elif truncated_mask.numel() == 0:
            done_mask = terminated_mask
        else:
            done_mask = terminated_mask | truncated_mask

        if _delay_fifo is not None:
            _delay_fifo.reset(done_mask)
        rollout_probe.update(obs, done_mask)
        if _figcam and _figcam_state["active"] is not None:
            _act = _figcam_state["active"]
            if (step - _act["t0"]) == _act["j"] * _figcam_pev:
                _u4 = raw_env.unwrapped if hasattr(raw_env, "unwrapped") else raw_env
                _cam4 = getattr(_u4, "topdown_camera", None)
                _ph = None
                if _cam4 is not None:
                    try:
                        _ph = _cam4.data.output["rgb"].torch[0].detach().cpu().numpy().astype("uint8")
                    except Exception as _fe:
                        print(f"[HiSAF][FigCam] grab failed: {_fe}")
                _act["photos"].append(_ph)
                try:
                    _act.setdefault("acts", []).append(actions[0].detach().cpu().numpy() if torch.is_tensor(actions) else None)
                    _act.setdefault("cols", []).append(bool(getattr(_u4, "_last_collision")[0]))
                except Exception as _re:
                    print(f"[HiSAF][FigCam] record failed: {_re}")
                _act["j"] += 1
                if _act["j"] == 1 and _figcam_amode in ("late", "first"):
                    for _an in ("_fig_robot_arrow", "_fig_obs_arrow"):
                        _mk = getattr(_u4, _an, None)
                        if _mk is not None:
                            _mk.set_visibility(_figcam_amode == "late")    # late: arrows on after photo 1; first: arrows off after photo 1
                if _act["j"] >= _figcam_pn:
                    import numpy as _fnp
                    _sid = _figcam_state["done"]
                    _kw = {"C": _act["C"], "pose": _fnp.array(_act["pose"], dtype=_fnp.float32)}
                    for _kn in ("T", "P", "FLOW", "ALPHA"):
                        if _act[_kn] is not None:
                            _kw[_kn] = _act[_kn]
                    import numpy as _np_rec
                    _acts = [a for a in _act.get("acts", []) if a is not None]
                    if len(_acts) == _figcam_pn:
                        _kw["ACTIONS"] = _np_rec.stack(_acts, axis=0)
                    if _act.get("cols"):
                        _kw["COLLIDED_WINDOW"] = _np_rec.array(any(_act["cols"])); _kw["COLLISION_AT_END"] = _np_rec.array(_act["cols"][-1])
                    _phs = [p for p in _act["photos"] if p is not None]
                    if len(_phs) == _figcam_pn:
                        _kw["PHOTOS"] = _fnp.stack(_phs, axis=0)
                    _fnp.savez_compressed(os.path.join(_figcam_out, f"shot_{_sid:03d}.npz"), **_kw)
                    print(f"[HiSAF][FigCam] saved shot {_sid} (photos={len(_phs)}/{_figcam_pn})")
                    _figcam_state["done"] += 1
                    _figcam_state["last"] = step
                    _figcam_state["active"] = None
        _ps_finalize(raw_env, done_mask)
        if done_mask.numel() > 0:
            done_mask = done_mask.bool()
            reached_goal = _raw_bool_attr_flat(raw_env, "_last_reached_goal", done_mask)
            collision = _raw_bool_attr_flat(raw_env, "_last_collision", done_mask)
            out_of_road = _raw_bool_attr_flat(raw_env, "_last_out_of_road", done_mask)
            if hasattr(raw_env, "_last_termination_out_of_road"):
                termination_out_of_road = _raw_bool_attr_flat(raw_env, "_last_termination_out_of_road", done_mask)
            else:
                termination_out_of_road = out_of_road
            if hasattr(raw_env, "_last_success_out_of_road"):
                success_out_of_road = _raw_bool_attr_flat(raw_env, "_last_success_out_of_road", done_mask)
            else:
                success_out_of_road = out_of_road
            fall_down = _raw_bool_attr_flat(raw_env, "_last_fall_down", done_mask)
            time_out = _raw_bool_attr_flat(raw_env, "_last_time_out", done_mask)

            goal_reach_success = reached_goal & (~collision) & (~fall_down)
            success = reached_goal & (~collision) & (~success_out_of_road) & (~fall_down)
            road_offset_ratio = _raw_float_attr_flat(raw_env, "_last_road_offset_ratio", done_mask, default=0.0)

            if _ep_steps.numel() == done_mask.numel():
                _dm_dev = done_mask.to(_ep_steps.device)
                eval_done_steps_sum += float(_ep_steps[_dm_dev].sum().cpu().item())
                eval_success_steps_sum += float(_ep_steps[_dm_dev & success.to(_ep_steps.device)].sum().cpu().item())
                _ep_steps[_dm_dev] = 0
            eval_done_count += float(done_mask.float().sum().cpu().item())
            eval_success_count += float((success & done_mask).float().sum().cpu().item())
            eval_goal_reach_success_count += float((goal_reach_success & done_mask).float().sum().cpu().item())
            eval_collision_count += float((collision & done_mask).float().sum().cpu().item())
            eval_out_of_road_count += float((out_of_road & done_mask).float().sum().cpu().item())
            eval_termination_out_of_road_count += float((termination_out_of_road & done_mask).float().sum().cpu().item())
            eval_success_out_of_road_count += float((success_out_of_road & done_mask).float().sum().cpu().item())
            eval_fall_count += float((fall_down & done_mask).float().sum().cpu().item())
            eval_timeout_count += float((time_out & done_mask).float().sum().cpu().item())
            done_float_eval = done_mask.float()
            eval_road_offset_ratio_done_sum += float((road_offset_ratio * done_float_eval).sum().cpu().item())
            eval_road_offset_done_count += float(done_float_eval.sum().cpu().item())
            eval_road_offset_gt_5pct_count += float(((road_offset_ratio >= 0.05) & done_mask).float().sum().cpu().item())
            eval_road_offset_gt_10pct_count += float(((road_offset_ratio >= 0.10) & done_mask).float().sum().cpu().item())
            eval_road_offset_gt_15pct_count += float(((road_offset_ratio >= 0.15) & done_mask).float().sum().cpu().item())

        if (step + 1) % max(1, int(args_cli.steps) // 5) == 0:
            print(f"[HiSAF][Eval] step {step + 1}/{args_cli.steps} (episodes={int(eval_done_count)})")

        # Fixed-N evaluation: stop once target episode count reached (fair cross-model comparison).
        if int(args_cli.target_episodes) > 0 and eval_done_count >= int(args_cli.target_episodes):
            print(f"[HiSAF][Eval] reached target_episodes={int(args_cli.target_episodes)} at step {step + 1} (done_count={int(eval_done_count)})")
            break

    elapsed_s = time.time() - start_time

    _probe_json = str(args_cli.output_json)
    _probe_json = (_probe_json[:-5] + "_probe.json") if _probe_json.endswith(".json") else (_probe_json + "_probe.json")
    if _hisaf_velprobe and len(_velprobe_H) > 0:
        import numpy as _vnp
        _out = os.environ.get("HISAF_VELPROBE_OUT", "outputs/v6_eval/velprobe/velprobe.npz")
        os.makedirs(os.path.dirname(_out), exist_ok=True)
        _H = torch.cat(_velprobe_H, dim=0).numpy()
        _vnp.savez_compressed(
            _out,
            H=_H,
            V=torch.cat(_velprobe_V, dim=0).numpy(),
            P=torch.cat(_velprobe_P, dim=0).numpy(),
            A=torch.cat(_velprobe_A, dim=0).numpy(),
        )
        print(f"[HiSAF][VelProbe] saved {_H.shape[0]} rows dim={_H.shape[1]} -> {_out}")

    rollout_probe.report(_probe_json)

    done_count = eval_done_count
    success_count = eval_success_count
    goal_reach_success_count = eval_goal_reach_success_count
    collision_count = eval_collision_count
    out_of_road_count = eval_out_of_road_count
    termination_out_of_road_count = eval_termination_out_of_road_count
    fall_count = eval_fall_count
    timeout_count = eval_timeout_count
    success_out_of_road_count = eval_success_out_of_road_count

    denom_done = max(done_count, 1.0)
    road_offset_denom = max(eval_road_offset_done_count, 1.0)
    denom_rewards = max(reward_numel, 1)

    result = {
        "task": args_cli.task,
        "model_type": os.environ.get("HISAF_MODEL_TYPE", os.environ.get("MODEL_TYPE", "<unset>")),
        "checkpoint": str(checkpoint),
        "scenario": _read_force_scenario_from_hydra_args(),
        "num_envs": int(args_cli.num_envs),
        "steps": int(args_cli.steps),
        "action_hold": action_hold,
        "action_delay_steps": int(_hisaf_action_delay),
        "action_delay_ms": float(_env_dt_ms * _hisaf_action_delay),
        "eval_policy": _hisaf_eval_policy,
        "ra_filter": _ra_path,
        "ra_intervention_rate": float(_ra_filter.intervention_rate()) if _ra_filter is not None else 0.0,
        "done_steps_sum": float(eval_done_steps_sum),
        "success_steps_sum": float(eval_success_steps_sum),
        "episode_len_s_mean": float(eval_done_steps_sum / max(eval_done_count, 1.0) * _env_dt_ms / 1000.0),
        "success_time_to_goal_s_mean": float(eval_success_steps_sum / max(eval_success_count, 1.0) * _env_dt_ms / 1000.0),
        "policy_query_count": policy_query_count,
        "seed": args_cli.seed,
        "elapsed_s": elapsed_s,
        "reward_sum": reward_sum,
        "reward_mean": reward_sum / denom_rewards,
        "reward_numel": reward_numel,
        "terminated_count": terminated_sum,
        "truncated_count": truncated_sum,
        "done_count": done_count,
        "success_count": success_count,
        "goal_reach_success_count": goal_reach_success_count,
        "collision_count": collision_count,
        "out_of_road_count": out_of_road_count,
        "termination_out_of_road_count": termination_out_of_road_count,
        "success_out_of_road_count": success_out_of_road_count,
        "success_road_tolerance_m": float(getattr(raw_env.cfg, "success_road_tolerance_m", 0.0)),
        "success_multi_dynamic_road_tolerance_m": float(
            getattr(raw_env.cfg, "success_multi_dynamic_road_tolerance_m", 0.0)
        ),
        "success_ignore_out_of_road": bool(getattr(raw_env.cfg, "success_ignore_out_of_road", False)),
        "hard_road_tolerance_m": float(getattr(raw_env.cfg, "hard_road_tolerance_m", 0.0)),
        "multi_dynamic_hard_road_tolerance_m": float(getattr(raw_env.cfg, "multi_dynamic_hard_road_tolerance_m", 0.0)),
        "multi_dynamic_ignore_out_of_road_termination": bool(getattr(raw_env.cfg, "multi_dynamic_ignore_out_of_road_termination", False)),
        "multi_dynamic_ignore_out_of_road_reward": bool(getattr(raw_env.cfg, "multi_dynamic_ignore_out_of_road_reward", False)),
        "fall_count": fall_count,
        "timeout_count": timeout_count,
        "success_rate_per_done": success_count / denom_done,
        "goal_reach_success_rate_per_done": goal_reach_success_count / denom_done,
        "road_offset_ratio_done_mean": eval_road_offset_ratio_done_sum / road_offset_denom,
        "road_offset_gt_5pct_count": eval_road_offset_gt_5pct_count,
        "road_offset_gt_5pct_rate_per_done": eval_road_offset_gt_5pct_count / denom_done,
        "road_offset_gt_10pct_count": eval_road_offset_gt_10pct_count,
        "road_offset_gt_10pct_rate_per_done": eval_road_offset_gt_10pct_count / denom_done,
        "road_offset_gt_15pct_count": eval_road_offset_gt_15pct_count,
        "road_offset_gt_15pct_rate_per_done": eval_road_offset_gt_15pct_count / denom_done,
        "collision_rate_per_done": collision_count / denom_done,
        "out_of_road_rate_per_done": out_of_road_count / denom_done,
        "termination_out_of_road_rate_per_done": termination_out_of_road_count / denom_done,
        "success_out_of_road_rate_per_done": success_out_of_road_count / denom_done,
        "fall_rate_per_done": fall_count / denom_done,
        "timeout_rate_per_done": timeout_count / denom_done,
        "cmd_vx_mean": _safe_float_attr(raw_env, "hisaf_cmd_vx_mean", 0.0),
        "cmd_vy_mean": _safe_float_attr(raw_env, "hisaf_cmd_vy_mean", 0.0),
        "heading_error_abs_mean": _safe_float_attr(raw_env, "hisaf_heading_error_abs_mean", 0.0),
        "near_danger_rate": _safe_float_attr(raw_env, "hisaf_near_danger_rate", 0.0),
        "danger_zone_rate": _safe_float_attr(raw_env, "hisaf_danger_zone_rate", 0.0),
        "interaction_zone_rate": _safe_float_attr(raw_env, "hisaf_interaction_zone_rate", 0.0),
    }

    if _fc_probe is not None:
        result["forecast_probe"] = _fc_probe.summary()
        print("[HiSAF][Forecast] per-horizon map error (target = observed BEV k steps later, warped back)")
        print(_fc_probe.table())

    out_path = Path(args_cli.output_json).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True))
    _ps_write()

    print("[HiSAF][Eval] Result:")
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"[HiSAF][Eval] Wrote: {out_path}")

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
