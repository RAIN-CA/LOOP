"""Video recording through the Isaac Lab 3.0 recorder API (``VideoRecorderCfg`` + Kit visualizer).

Isaac Lab 3.0 removed the ``gym.wrappers.RecordVideo`` / ``render_mode="rgb_array"`` path
(migration guide, "Video Recording"). Frames now come from the active visualizer or a scene
sensor, configured on the environment config before the simulation is launched
(docs/source/features/record_video.rst and scripts/tutorials/07_visualizers/run_video_recording.py
in the pinned checkout). This module wraps that recipe for the HiSAF scripts:

* a :class:`~isaaclab_visualizers.kit.KitVisualizerCfg` whose viewport camera tracks the robot
  (``origin_type="asset"`` + ``origin_track_path="robot"``), headless unless ``--viz kit`` was
  requested on the command line;
* one :class:`~isaaclab.envs.utils.video_recorder_cfg.VideoRecorderCfg` with
  ``source="visualizer:kit"`` writing ``<output_dir>/<prefix>_0000.mp4``;
* ``args_cli.enable_cameras = True`` -- headless Kit capture needs the offscreen renderer;
* ``args_cli.headless = True`` + ``HEADLESS=1`` unless ``--viz kit`` -- a Kit visualizer cfg alone
  would let AppLauncher open a window.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

# Kit visualizer camera offsets (relative to the tracked robot root when follow_robot=True).
DEFAULT_EYE = (-3.2, -3.0, 2.2)
DEFAULT_LOOKAT = (1.2, 0.0, 0.25)


def cli_requests_kit_window(args_cli: argparse.Namespace) -> bool:
    """True when ``--viz`` on the command line asked for the interactive Kit viewport."""
    viz = getattr(args_cli, "visualizer", None) or []
    if isinstance(viz, str):
        viz = [viz]
    return "kit" in [str(v).lower() for v in viz]


def configure_video_recording(
    env_cfg: Any,
    args_cli: argparse.Namespace,
    *,
    output_dir: str,
    video_length: int,
    fps: int | None = None,
    prefix: str = "play",
    step_offset: int = 5,
    follow_robot: bool = True,
    env_index: int = 0,
    eye: tuple[float, float, float] = DEFAULT_EYE,
    lookat: tuple[float, float, float] = DEFAULT_LOOKAT,
    width: int = 1280,
    height: int = 720,
    focal_length: float = 18.0,
) -> str:
    """Attach a Kit-viewport recorder to ``env_cfg``; returns the absolute output directory.

    Must be called BEFORE :func:`isaaclab.app.launch_simulation` / ``AppLauncher`` so the launcher
    sees the Kit runtime requirement and the camera flag.
    """
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
    from isaaclab_visualizers.kit import KitVisualizerCfg

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    kit = KitVisualizerCfg(
        headless=not cli_requests_kit_window(args_cli),
        eye=tuple(float(v) for v in eye),
        lookat=tuple(float(v) for v in lookat),
        focal_length=float(focal_length),
        window_width=int(width),
        window_height=int(height),
    )
    if follow_robot:
        kit.origin_type = "asset"
        kit.origin_track_path = "robot"
        kit.origin_env_index = int(env_index)
    else:
        kit.origin_type = "env"
        kit.origin_env_index = int(env_index)

    recorder = VideoRecorderCfg(
        source="visualizer:kit",
        output_dir=output_dir,
        output_filename_prefix=prefix,
        video_length=int(video_length),
        video_interval=0,
        step_offset=int(step_offset),
        fps=fps,
    )
    env_cfg.sim.visualizer_cfgs = [kit]
    env_cfg.video_recorders = [recorder]
    # Headless Kit capture renders through the Replicator offscreen pipeline, which only exists
    # when cameras are enabled (record_video.rst, "Limitations and compatibility").
    args_cli.enable_cameras = True
    if kit.headless:
        # A Kit visualizer in the config makes AppLauncher "allow non-headless" (it then falls back to
        # the HEADLESS env var, default 0 = window). Pin headless explicitly: the launcher honours a
        # ``headless`` launcher arg, and KitVisualizer honours HEADLESS=1 for its on-demand capture path.
        args_cli.headless = True
        os.environ["HEADLESS"] = "1"
    print(
        "[HiSAF][video] Kit viewport recorder:",
        f"dir={output_dir}",
        f"prefix={prefix}",
        f"length={video_length} steps (+{step_offset} warm-up)",
        f"fps={fps if fps is not None else 'auto'}",
        f"{width}x{height}",
        f"camera={'follows robot env ' + str(env_index) if follow_robot else 'fixed at env origin ' + str(env_index)}",
        f"eye={kit.eye} lookat={kit.lookat}",
        f"headless={kit.headless}",
    )
    return output_dir


def recorder_total_steps(env_cfg: Any) -> int | None:
    """Number of env steps needed for the first clip to be flushed (video_length + step_offset)."""
    recorders = getattr(env_cfg, "video_recorders", None) or []
    if not recorders:
        return None
    rec = recorders[0]
    return int(rec.video_length) + int(getattr(rec, "step_offset", 0))
