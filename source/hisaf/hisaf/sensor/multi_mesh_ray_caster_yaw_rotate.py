"""Fourth ray-alignment mode for MultiMeshRayCaster: ray STARTS *and* DIRECTIONS follow body yaw only.

Ported (same semantics, same class/field names) from the user's own
REASAN_migrate/go2_lidar_migrate/sensor/multi_mesh_ray_caster_yaw_rotate.py -- the sensor the
REASAN stage-2 filter checkpoint was trained with (params/env.yaml: ray_alignment=yaw,
rotate_yaw_directions=true), which in turn reproduces the original REASAN
raycaster_dynamic.py attach_yaw_only=True + attach_yaw_only_rotate=True (lines 361-364).

Isaac Lab 3.0 (pinned checkout 91a0906f, isaaclab 17.0.2) -- verified against
source/isaaclab/isaaclab/sensors/ray_caster/{base_ray_caster.py,kernels.py,base_multi_mesh_ray_caster.py}:
  * ``BaseRayCaster._update_ray_infos(env_mask)`` runs ``update_ray_caster_kernel`` (warp) which, for
    ``ray_alignment="yaw"``, rotates only the ray STARTS by the yaw-only quaternion and copies the
    local DIRECTIONS unchanged into ``self._ray_directions_w`` (a ``wp.array`` of ``wp.vec3f``,
    shape ``(num_envs, num_rays)``) -- exactly the 2.3.2 behaviour, so post-rotating that buffer is
    still sufficient;
  * ``BaseMultiMeshRayCaster._update_buffers_impl(env_mask)`` calls ``_update_ray_infos(env_mask)``
    first and then raycasts ``self._ray_directions_w``;
  * sensor poses are ``self._data.quat_w`` (``wp.quatf``, XYZW) and the local pattern is
    ``self.ray_directions`` (a ProxyArray over ``wp.vec3f`` ``(num_envs, num_rays)``);
  * ``ray_mesh_ids`` is already allocated 2-D ``(num_envs, num_rays)`` in 3.0, so the 2.x
    re-allocation workaround is gone.
"""

from __future__ import annotations

import torch
import warp as wp
from isaaclab.sensors import MultiMeshRayCaster, MultiMeshRayCasterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_yaw


@configclass
class MultiMeshRayCasterYawRotateCfg(MultiMeshRayCasterCfg):
    """MultiMeshRayCasterCfg + one switch. class_type is assigned after the sensor class below."""

    class_type: type = None
    rotate_yaw_directions: bool = False
    """Also rotate ray DIRECTIONS by the sensor yaw (roll/pitch ignored). Only used when
    ray_alignment == "yaw". False reproduces the stock IsaacLab behaviour exactly."""


class MultiMeshRayCasterYawRotate(MultiMeshRayCaster):
    """Stock yaw alignment for the starts, plus yaw-only rotation of the directions."""

    cfg: MultiMeshRayCasterYawRotateCfg

    def _update_ray_infos(self, env_mask: wp.array):
        super()._update_ray_infos(env_mask)
        if self.cfg.rotate_yaw_directions and self.cfg.ray_alignment == "yaw":
            # zero-copy torch views over the warp buffers: [N, 4] (xyzw) and [N, R, 3]
            quat_w = self._data.quat_w.torch
            dirs_local = self.ray_directions.torch
            dirs_w = wp.to_torch(self._ray_directions_w)
            num_rays = int(dirs_local.shape[1])
            rotated = quat_apply_yaw(quat_w.unsqueeze(1).expand(-1, num_rays, -1).reshape(-1, 4), dirs_local.reshape(-1, 3))
            dirs_w.copy_(rotated.reshape(dirs_w.shape))


MultiMeshRayCasterYawRotateCfg.class_type = MultiMeshRayCasterYawRotate
