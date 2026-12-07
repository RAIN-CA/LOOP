"""Curriculum warm start: train with RSL-RL from a previous stage's weights but a fresh optimizer.

Isaac Lab 3.0's unified rsl_rl backend resumes with ``--checkpoint <path|run_dir>`` and calls
``runner.load(resume_path)``, which in rsl-rl 5.x restores actor, critic, optimizer and the
iteration counter (``PPO.load`` with ``load_cfg=None``). The 2.x curriculum reset the optimizer
(``load_optimizer=False``) to avoid the stage-transition blow-up, so this shim patches
``OnPolicyRunner.load`` to pass a ``load_cfg`` without the optimizer before delegating to the
unified ``isaaclab train`` command. Everything else (actor/critic weights incl. the observation
normalizers, iteration counter) is restored exactly as before.

Usage:
    python scripts/rsl_rl/train_with_hisaf_tasks_policy_only.py --task <task> --checkpoint <prev_run_dir|model.pt> ...
"""

from __future__ import annotations

import sys

from hisaf.compat import strip_legacy_launcher_flags

import hisaf.tasks  # noqa: F401
from isaaclab.cli import train


def _install_policy_only_load_patch() -> None:
    from rsl_rl.runners import OnPolicyRunner

    if getattr(OnPolicyRunner.load, "_hisaf_policy_only", False):
        return
    _orig_load = OnPolicyRunner.load

    # rsl-rl 5.x signature: load(path, load_cfg=None, strict=True, map_location=None)
    _POLICY_ONLY_LOAD_CFG = {"actor": True, "critic": True, "optimizer": False, "iteration": True, "rnd": True}

    def _load(self, path, load_cfg=None, *args, **kwargs):
        print("[HiSAF] policy-only checkpoint loading: runner.load(..., load_cfg=optimizer=False)")
        return _orig_load(self, path, dict(_POLICY_ONLY_LOAD_CFG), *args, **kwargs)

    _load._hisaf_policy_only = True
    OnPolicyRunner.load = _load


argv, _ = strip_legacy_launcher_flags(sys.argv[1:])
if "--rl_library" not in argv:
    argv = ["--rl_library", "rsl_rl", *argv]
_install_policy_only_load_patch()
train(argv)
