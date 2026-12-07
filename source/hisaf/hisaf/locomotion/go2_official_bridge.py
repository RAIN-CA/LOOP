from __future__ import annotations

"""IsaacLab-official-style Go2 flat locomotion bridge.

This module is the single maintained bridge between the HiSAF high-level
avoidance model and the low-level Unitree Go2 velocity-locomotion prior.

Design reference:
    IsaacLab manager-based velocity locomotion task:

        isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg
        isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg
        isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg
        isaaclab.envs.mdp.observations
        isaaclab.envs.mdp.actions.joint_actions

Important official behaviors reproduced here:
    1. Observation order is the manager-based Go2 flat policy order:
         base_lin_vel
         base_ang_vel
         projected_gravity
         generated_commands("base_velocity")
         joint_pos_rel
         joint_vel_rel
         last_action

    2. Observation terms are raw IsaacLab MDP terms. Do not apply legged_gym-style
       manual scales such as base_lin_vel * 2.0 or joint_vel * 0.05 here.

    3. JointPositionAction behavior is:
         processed_action = raw_action * scale + default_joint_pos
       with scale = 0.25 for Unitree Go2 flat locomotion.
       Raw action is not clamped unless an explicit clip is configured.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import os
import torch


@dataclass(frozen=True)
class Go2FlatLocomotionSpec:
    """Static spec mirroring IsaacLab's Unitree Go2 flat velocity policy.

    Keep this spec small and explicit so future changes are localized.
    """

    obs_dim: int = 48
    action_dim: int = 12
    action_scale: float = 0.25
    actor_hidden_dims: tuple[int, int, int] = (128, 128, 128)
    critic_hidden_dims: tuple[int, int, int] = (128, 128, 128)
    activation: str = "elu"
    joint_names: tuple[str, ...] = (".*",)
    preserve_order: bool = False


GO2_FLAT_LOCOMOTION_SPEC = Go2FlatLocomotionSpec()


class Go2FlatObsBuilder:
    """Build IsaacLab manager-based Go2 flat velocity observation.

    This intentionally mirrors IsaacLab observation functions instead of
    re-inventing a custom layout.

    Official equivalent terms:
        mdp.base_lin_vel          -> robot.data.root_lin_vel_b
        mdp.base_ang_vel          -> robot.data.root_ang_vel_b
        mdp.projected_gravity     -> robot.data.projected_gravity_b
        mdp.generated_commands    -> command manager's base_velocity command
        mdp.joint_pos_rel         -> joint_pos - default_joint_pos
        mdp.joint_vel_rel         -> joint_vel - default_joint_vel
        mdp.last_action           -> action_manager raw action

    Note:
        The official play config disables observation corruption/noise. This
        bridge is an inference/deployment bridge, so it builds deterministic
        clean observations.
    """

    def __init__(self, spec: Go2FlatLocomotionSpec = GO2_FLAT_LOCOMOTION_SPEC):
        self.spec = spec
        self._debug_counter = 0

    def build(
        self,
        robot,
        locomotion_command_b: torch.Tensor,
        last_action: torch.Tensor,
    ) -> torch.Tensor:
        # Isaac Lab 3.0: data properties are ProxyArrays; `.torch` is the zero-copy tensor view
        # (mirrors isaaclab.envs.mdp.observations.{base_lin_vel, base_ang_vel, projected_gravity,
        # joint_pos_rel, joint_vel_rel} in the pinned 3.0 checkout).
        joint_pos_rel = robot.data.joint_pos.torch - robot.data.default_joint_pos.torch
        joint_vel_rel = robot.data.joint_vel.torch - robot.data.default_joint_vel.torch

        obs = torch.cat(
            [
                robot.data.root_lin_vel_b.torch,
                robot.data.root_ang_vel_b.torch,
                robot.data.projected_gravity_b.torch,
                locomotion_command_b,
                joint_pos_rel,
                joint_vel_rel,
                last_action,
            ],
            dim=-1,
        )

        if obs.shape[-1] != self.spec.obs_dim:
            raise RuntimeError(
                f"Go2 flat locomotion obs dim mismatch: got {obs.shape[-1]}, expected {self.spec.obs_dim}"
            )

        self._maybe_debug(obs, locomotion_command_b, last_action)
        return obs

    def _maybe_debug(
        self,
        obs: torch.Tensor,
        locomotion_command_b: torch.Tensor,
        last_action: torch.Tensor,
    ) -> None:
        if os.environ.get("HISAF_LOCO_OBS_DEBUG", "0") != "1":
            return

        every = max(1, int(os.environ.get("HISAF_LOCO_OBS_DEBUG_EVERY", "30")))
        max_print = max(1, int(os.environ.get("HISAF_LOCO_OBS_DEBUG_MAX", "240")))

        if self._debug_counter < max_print and self._debug_counter % every == 0:
            try:
                o0 = obs[0].detach().cpu()
                print("[HiSAF][LOCO_OBS_DEBUG][official_no_scale]")
                print("  obs_shape:", tuple(obs.shape))
                print("  command_b_0:", locomotion_command_b[0].detach().cpu().tolist())
                print("  obs_0_base_lin_vel_0_3:", o0[0:3].tolist())
                print("  obs_0_base_ang_vel_3_6:", o0[3:6].tolist())
                print("  obs_0_projected_gravity_6_9:", o0[6:9].tolist())
                print("  obs_0_command_9_12:", o0[9:12].tolist())
                print("  obs_0_joint_pos_rel_12_24:", o0[12:24].tolist())
                print("  obs_0_joint_vel_rel_24_36:", o0[24:36].tolist())
                print("  obs_0_last_action_36_48:", o0[36:48].tolist())
                print("  last_action_0:", last_action[0].detach().cpu().tolist())
            except Exception as exc:
                print("[HiSAF][LOCO_OBS_DEBUG][WARN]", repr(exc))

        self._debug_counter += 1


def build_isaaclab_go2_flat_obs(
    robot,
    locomotion_command_b: torch.Tensor,
    last_action: torch.Tensor,
) -> torch.Tensor:
    """Backward-compatible functional entry point.

    New code should prefer Go2FlatObsBuilder, but this function is kept because
    old scripts import build_isaaclab_go2_flat_obs directly.
    """

    return Go2FlatObsBuilder().build(robot, locomotion_command_b, last_action)


class Go2OfficialJointPositionActionBridge:
    """DirectRLEnv-side reproduction of IsaacLab JointPositionAction.

    Official IsaacLab JointPositionAction:
        raw_actions are stored as the action-manager action;
        processed_actions = raw_actions * scale + offset;
        for use_default_offset=True, offset is default_joint_pos;
        apply_actions() calls set_joint_position_target(processed_actions, joint_ids).

    This bridge keeps the same behavior without requiring a ManagerBasedEnv.
    """

    def __init__(
        self,
        robot,
        num_envs: int,
        device: str,
        *,
        scale: float = GO2_FLAT_LOCOMOTION_SPEC.action_scale,
        joint_names: Sequence[str] = GO2_FLAT_LOCOMOTION_SPEC.joint_names,
        preserve_order: bool = GO2_FLAT_LOCOMOTION_SPEC.preserve_order,
        clip: dict[str, tuple[float, float]] | None = None,
    ):
        self.robot = robot
        self.num_envs = int(num_envs)
        self.device = device
        self.scale = float(scale)
        self.joint_names_expr = list(joint_names)
        self.preserve_order = bool(preserve_order)
        self.clip = clip

        joint_ids, joint_names_resolved = robot.find_joints(
            self.joint_names_expr,
            preserve_order=self.preserve_order,
        )

        self.joint_names = list(joint_names_resolved)
        self._joint_ids_list = list(joint_ids)

        num_robot_joints = int(getattr(robot, "num_joints", len(self.joint_names)))
        if len(self._joint_ids_list) == num_robot_joints and not self.preserve_order:
            # Same optimization as IsaacLab JointAction: if all joints are used
            # and order does not need preservation, use slice(None).
            self.joint_ids = slice(None)
        else:
            self.joint_ids = self._joint_ids_list

        self.action_dim = len(self._joint_ids_list)
        self.raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self.processed_actions = torch.zeros_like(self.raw_actions)

        print("[HiSAF][LOCO_BRIDGE] Official JointPositionAction bridge initialized")
        print("  joint_names:", self.joint_names)
        print("  joint_ids:", self._joint_ids_list)
        print("  action_dim:", self.action_dim)
        print("  scale:", self.scale)
        print("  preserve_order:", self.preserve_order)
        print("  clip:", self.clip)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self.raw_actions.zero_()
            self.processed_actions.zero_()
        else:
            self.raw_actions[env_ids] = 0.0
            self.processed_actions[env_ids] = 0.0

    def process_actions(self, raw_actions: torch.Tensor) -> torch.Tensor:
        """Process raw policy actions exactly like IsaacLab JointPositionAction.

        Args:
            raw_actions: [num_envs, action_dim] raw low-level policy output.

        Returns:
            processed joint position targets for the selected joints.
        """

        if raw_actions.shape != self.raw_actions.shape:
            raise RuntimeError(
                f"Go2 locomotion raw action shape mismatch: got {tuple(raw_actions.shape)}, "
                f"expected {tuple(self.raw_actions.shape)}"
            )

        action_for_processing = raw_actions

        # Debug-only switch. Official behavior is no unconditional raw clamp.
        if os.environ.get("HISAF_DIRECT_LOCO_CLAMP_ACTION", "0") == "1":
            action_for_processing = torch.clamp(action_for_processing, -1.0, 1.0)

        self.raw_actions[:] = raw_actions

        offset = self.robot.data.default_joint_pos.torch[:, self.joint_ids]
        processed = action_for_processing * self.scale + offset

        # Keep clip support explicit, but default None to match current Go2 cfg.
        if self.clip is not None:
            raise NotImplementedError(
                "Dict action clip parsing is intentionally not implemented yet. "
                "Official Go2 flat cfg does not configure action clip."
            )

        self.processed_actions[:] = processed
        return self.processed_actions

    def make_full_joint_position_target(self, raw_actions: torch.Tensor) -> torch.Tensor:
        """Return a full robot joint target tensor for DirectRLEnv debug/compatibility."""

        processed = self.process_actions(raw_actions)
        target = self.robot.data.default_joint_pos.torch.clone()
        target[:, self.joint_ids] = processed
        return target

    def apply_full_target(self, target: torch.Tensor) -> None:
        """Apply full joint target to IsaacLab articulation.

        This is used by current DirectRLEnv integration because existing debug
        code stores a full locomotion_joint_pos_target tensor.

        Isaac Lab 3.0 moved the joint command setters from Articulation to the
        ActuatorCollection (``articulation.actuators.target_command.set_position_index``,
        keyword-only); ``Articulation.set_joint_position_target`` is a deprecated
        forwarder. The official JointPositionAction calls the same setter.
        """

        self.robot.actuators.target_command.set_position_index(value=target)


class JointPDStandLocomotion:
    """Fallback policy: hold default pose."""

    def reset(self, env_ids=None):
        pass

    def act(self, robot, locomotion_command_b: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        del locomotion_command_b, last_action
        default_joint_pos = robot.data.default_joint_pos.torch
        return torch.zeros(default_joint_pos.shape, device=default_joint_pos.device)


class IsaacLabOfficialGo2FlatLocomotion:
    """JIT policy wrapper for exported IsaacLab Go2 flat locomotion policies."""

    def __init__(self, policy_path: str | Path, device: str):
        self.policy_path = Path(policy_path).expanduser()
        self.device = device
        self.obs_builder = Go2FlatObsBuilder()

        if not self.policy_path.exists():
            raise FileNotFoundError(f"Go2 locomotion policy not found: {self.policy_path}")

        self.policy = torch.jit.load(str(self.policy_path), map_location=device)
        self.policy.eval()

        print(f"[HiSAF] Loaded Go2 locomotion JIT policy: {self.policy_path}")

    def reset(self, env_ids=None):
        pass

    @torch.no_grad()
    def act(self, robot, locomotion_command_b: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        obs = self.obs_builder.build(robot, locomotion_command_b, last_action)
        action = self.policy(obs)
        if isinstance(action, (tuple, list)):
            action = action[0]
        return action


class RslRlGo2FlatLocomotion:
    """RSL-RL checkpoint wrapper for the IsaacLab Go2 flat locomotion prior.

    This class intentionally only handles policy inference. Observation creation
    and JointPositionAction processing are delegated to Go2FlatObsBuilder and
    Go2OfficialJointPositionActionBridge.
    """

    def __init__(self, policy_path: str | Path, device: str):
        self.policy_path = Path(policy_path).expanduser()
        self.device = device
        self.spec = GO2_FLAT_LOCOMOTION_SPEC
        self.obs_builder = Go2FlatObsBuilder(self.spec)

        if not self.policy_path.exists():
            raise FileNotFoundError(f"Go2 RSL-RL locomotion checkpoint not found: {self.policy_path}")

        try:
            from rsl_rl.modules import ActorCritic
        except Exception as exc:
            raise RuntimeError("Failed to import rsl_rl.modules.ActorCritic") from exc

        self.policy = self._build_actor_critic(ActorCritic).to(device)
        self._use_tensordict_obs = hasattr(self.policy, "obs_groups")

        checkpoint = torch.load(str(self.policy_path), map_location=device, weights_only=False)
        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("actor_critic_state_dict")
                or checkpoint.get("policy_state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint

        if isinstance(state_dict, dict) and "model" in state_dict and isinstance(state_dict["model"], dict):
            state_dict = state_dict["model"]

        load_result = self.policy.load_state_dict(state_dict, strict=False)
        missing, unexpected = self._parse_load_result(load_result)

        self.policy.eval()

        print(f"[HiSAF] Loaded Go2 RSL-RL locomotion checkpoint: {self.policy_path}")
        print(f"[HiSAF] RSL-RL locomotion policy class: {type(self.policy).__name__}")
        if missing:
            print(f"[HiSAF][WARN] RSL-RL locomotion missing keys: {list(missing)[:20]}")
        if unexpected:
            print(f"[HiSAF][WARN] RSL-RL locomotion unexpected keys: {list(unexpected)[:20]}")

        actor_missing = [k for k in missing if isinstance(k, str) and k.startswith("actor.")]
        if len(actor_missing) > 0 and len(actor_missing) >= 6:
            raise RuntimeError(
                "RSL-RL locomotion checkpoint did not load actor weights correctly. "
                f"Example missing keys: {actor_missing[:10]}"
            )

    def _parse_load_result(self, load_result):
        missing = []
        unexpected = []

        if isinstance(load_result, tuple) and len(load_result) == 2:
            missing, unexpected = load_result
        elif hasattr(load_result, "missing_keys") and hasattr(load_result, "unexpected_keys"):
            missing = list(load_result.missing_keys)
            unexpected = list(load_result.unexpected_keys)
        elif isinstance(load_result, bool):
            print(f"[HiSAF] RSL-RL load_state_dict returned bool: {load_result}")
            if not load_result:
                raise RuntimeError("RSL-RL locomotion load_state_dict returned False")
        elif load_result is None:
            print("[HiSAF] RSL-RL load_state_dict returned None")
        else:
            print(f"[HiSAF][WARN] Unknown load_state_dict return type: {type(load_result)} -> {load_result}")

        return missing, unexpected

    def _build_actor_critic(self, ActorCritic):
        import inspect

        common_kwargs = dict(
            num_actions=self.spec.action_dim,
            actor_hidden_dims=list(self.spec.actor_hidden_dims),
            critic_hidden_dims=list(self.spec.critic_hidden_dims),
            activation=self.spec.activation,
            init_noise_std=1.0,
            noise_std_type="scalar",
        )

        sig = inspect.signature(ActorCritic)
        print(f"[HiSAF] RSL-RL ActorCritic signature: {sig}")

        if "obs" in sig.parameters and "obs_groups" in sig.parameters:
            try:
                from tensordict import TensorDict
            except Exception as exc:
                raise RuntimeError("New RSL-RL ActorCritic API requires tensordict.TensorDict") from exc

            attempts = [
                (
                    "tensordict_vector_policy_critic",
                    TensorDict(
                        {
                            "policy": torch.zeros(self.spec.obs_dim),
                            "critic": torch.zeros(self.spec.obs_dim),
                        },
                        batch_size=[],
                    ),
                    {"policy": ["policy"], "critic": ["critic"]},
                ),
                (
                    "tensordict_batched_policy_critic",
                    TensorDict(
                        {
                            "policy": torch.zeros(1, self.spec.obs_dim),
                            "critic": torch.zeros(1, self.spec.obs_dim),
                        },
                        batch_size=[1],
                    ),
                    {"policy": ["policy"], "critic": ["critic"]},
                ),
            ]

            errors = []
            for name, obs, obs_groups in attempts:
                try:
                    print(f"[HiSAF] Trying new ActorCritic API: {name}")
                    return ActorCritic(obs=obs, obs_groups=obs_groups, **common_kwargs)
                except Exception as exc:
                    errors.append(f"{name}: {type(exc).__name__}: {exc}")

            raise RuntimeError(
                "Failed to construct RSL-RL ActorCritic with TensorDict API. Attempts:\n"
                + "\n".join(errors)
            )

        try:
            print("[HiSAF] Trying old ActorCritic API with num_actor_obs / num_critic_obs")
            return ActorCritic(
                num_actor_obs=self.spec.obs_dim,
                num_critic_obs=self.spec.obs_dim,
                **common_kwargs,
            )
        except TypeError:
            print("[HiSAF] Trying older positional ActorCritic API")
            return ActorCritic(
                self.spec.obs_dim,
                self.spec.obs_dim,
                self.spec.action_dim,
                actor_hidden_dims=list(self.spec.actor_hidden_dims),
                critic_hidden_dims=list(self.spec.critic_hidden_dims),
                activation=self.spec.activation,
                init_noise_std=1.0,
            )

    def reset(self, env_ids=None):
        pass

    @torch.no_grad()
    def act(self, robot, locomotion_command_b: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        obs_tensor = self.obs_builder.build(robot, locomotion_command_b, last_action)

        obs = obs_tensor
        if self._use_tensordict_obs:
            try:
                from tensordict import TensorDict
            except Exception as exc:
                raise RuntimeError("RSL-RL ActorCritic expects TensorDict obs") from exc

            obs_groups = getattr(self.policy, "obs_groups", {})
            required_keys = set()
            for group_keys in obs_groups.values():
                for key in group_keys:
                    required_keys.add(key)

            if not required_keys:
                required_keys = {"policy"}

            obs = TensorDict(
                {key: obs_tensor for key in required_keys},
                batch_size=[obs_tensor.shape[0]],
                device=obs_tensor.device,
            )

        if hasattr(self.policy, "act_inference"):
            action = self.policy.act_inference(obs)
        elif hasattr(self.policy, "actor"):
            action = self.policy.actor(obs)
        else:
            action = self.policy.act(obs)

        if isinstance(action, (tuple, list)):
            action = action[0]

        if action.shape[-1] != self.spec.action_dim:
            raise RuntimeError(
                f"Go2 locomotion action dim mismatch: got {action.shape[-1]}, expected {self.spec.action_dim}"
            )

        return action
