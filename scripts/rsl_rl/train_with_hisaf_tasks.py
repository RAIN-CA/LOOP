"""Train the Go2 locomotion prior with RSL-RL through the Isaac Lab 3.0 unified entrypoint.

Isaac Lab 3.0 removed scripts/reinforcement_learning/rsl_rl/train.py; the unified command is
``isaaclab train --rl_library rsl_rl ...`` (docs: migration guide, "Reinforcement Learning CLI
Entrypoints"). HiSAF tasks are registered through the ``isaaclab.tasks`` entry point of the
hisaf package (setup.py), and imported here explicitly as well.

Usage (same arguments as the 2.x wrapper, minus ``--headless`` which is now the default):
    python scripts/rsl_rl/train_with_hisaf_tasks.py --task Isaac-HiSAF-Go2-Flat-Locomotion-Basic-2ms-v0 \
        --num_envs 4096 --max_iterations 3000 --seed 42
"""

from __future__ import annotations

import sys

from hisaf.compat import strip_legacy_launcher_flags

import hisaf.tasks  # noqa: F401
from isaaclab.cli import train

argv, _ = strip_legacy_launcher_flags(sys.argv[1:])
if "--rl_library" not in argv:
    argv = ["--rl_library", "rsl_rl", *argv]
train(argv)
