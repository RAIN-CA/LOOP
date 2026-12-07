"""Small helpers for the Isaac Lab 3.0 API surface (pure torch, importable before Kit starts).

Isaac Lab 3.0 changed three things that touch almost every line of the HiSAF env
(docs/source/migration/migrating_to_isaaclab_3-0.rst in the pinned checkout):

* quaternions are ``(x, y, z, w)`` everywhere (2.x used ``(w, x, y, z)``);
* ``asset.data.*`` / ``sensor.data.*`` return :class:`isaaclab.utils.warp.ProxyArray`
  (use ``.torch`` for a zero-copy :class:`torch.Tensor` view);
* ``--headless`` / ``--enable_cameras`` are no longer CLI flags of ``AppLauncher``
  (headless is the default; ``--viz kit`` opens the viewport; cameras are enabled
  programmatically through ``args_cli.enable_cameras``).

Nothing here imports ``isaaclab`` so the module is safe in unit tests and in the
pre-Kit config resolution path.
"""

from __future__ import annotations

import torch

IDENTITY_QUAT_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
"""Identity rotation in the Isaac Lab 3.0 ``(x, y, z, w)`` convention."""


def yaw_from_quat_xyzw(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Yaw angle [rad] of a batch of ``(x, y, z, w)`` quaternions. Shape ``[N, 4] -> [N]``."""
    x = quat_xyzw[:, 0]
    y = quat_xyzw[:, 1]
    z = quat_xyzw[:, 2]
    w = quat_xyzw[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_xyzw_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    """Pure-yaw ``(x, y, z, w)`` quaternions from yaw angles [rad]. Shape ``[N] -> [N, 4]``."""
    quat = torch.zeros((yaw.shape[0], 4), device=yaw.device, dtype=torch.float32)
    half = 0.5 * yaw
    quat[:, 2] = torch.sin(half)
    quat[:, 3] = torch.cos(half)
    return quat


def env_ids_to_long(env_ids, num_envs: int, device) -> torch.Tensor:
    """Normalise the ``env_ids`` Isaac Lab hands to ``_reset_idx`` into a ``torch.long`` tensor.

    Isaac Lab 3.0 passes ``int32`` tensors (``DirectRLEnv.reset`` / ``_reset_envs_from_buffer``)
    and ``None`` means "all environments"; HiSAF keeps all its own index tensors as ``long``.
    """
    if env_ids is None:
        return torch.arange(num_envs, device=device, dtype=torch.long)
    if not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(list(env_ids), device=device)
    return env_ids.to(device=device, dtype=torch.long)


def strip_legacy_launcher_flags(argv: list[str]) -> tuple[list[str], dict[str, bool]]:
    """Remove Isaac Lab 2.x launcher flags that 3.0's ``AppLauncher`` no longer accepts.

    ``--headless`` is dropped (3.0 runs headless unless ``--viz kit`` is given) and
    ``--enable_cameras`` is dropped but reported so the caller can set
    ``args_cli.enable_cameras = True``. Everything else is passed through untouched, so
    old shell scripts keep working while they are migrated.

    Returns:
        ``(filtered_argv, flags)`` with ``flags = {"headless": bool, "enable_cameras": bool}``.
    """
    flags = {"headless": False, "enable_cameras": False}
    out: list[str] = []
    for arg in argv:
        if arg == "--headless":
            flags["headless"] = True
            continue
        if arg == "--enable_cameras":
            flags["enable_cameras"] = True
            continue
        out.append(arg)
    if flags["headless"]:
        print("[HiSAF][compat] '--headless' is not an Isaac Lab 3.0 flag; it is ignored (headless is the default,"
              " use '--viz kit' for the viewport).")
    if flags["enable_cameras"]:
        print("[HiSAF][compat] '--enable_cameras' is not an Isaac Lab 3.0 flag; enabling cameras programmatically.")
    return out, flags
