"""Play a Go2 locomotion-prior checkpoint with RSL-RL through the Isaac Lab 3.0 unified entrypoint.

``isaaclab play --rl_library rsl_rl --task <task> --checkpoint <path|latest|best>`` (3.0 unified CLI).
Pass ``--viz kit`` for the viewport; headless is the default.
"""

from __future__ import annotations

import sys

from hisaf.compat import strip_legacy_launcher_flags

import hisaf.tasks  # noqa: F401
from isaaclab.cli import play

argv, _ = strip_legacy_launcher_flags(sys.argv[1:])
if "--rl_library" not in argv:
    argv = ["--rl_library", "rsl_rl", *argv]
play(argv)
