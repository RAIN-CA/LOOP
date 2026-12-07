from __future__ import annotations

# Isaac Lab 3.0 moved the velocity tasks to isaaclab_tasks.core.velocity (2.x: isaaclab_tasks.manager_based...).
from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
)


class HiSAFGo2FlatLocomotionBasicPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """RSL-RL PPO config for HiSAF Go2 flat locomotion basic task."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "hisaf_go2_flat_locomotion_basic"

        # Stabilize the critic: normalize observations for actor and critic so the
        # value-function loss cannot diverge to inf on long / high-speed runs.
        # Isaac Lab 3.0 / rsl-rl 5.x: the knobs live on the actor/critic model cfgs
        # (2.x: policy.actor_obs_normalization / policy.critic_obs_normalization).
        for model_name in ("actor", "critic"):
            model_cfg = getattr(self, model_name, None)
            if model_cfg is not None and hasattr(model_cfg, "obs_normalization"):
                model_cfg.obs_normalization = True
        policy_cfg = getattr(self, "policy", None)
        if policy_cfg is not None:
            if hasattr(policy_cfg, "actor_obs_normalization"):
                policy_cfg.actor_obs_normalization = True
            if hasattr(policy_cfg, "critic_obs_normalization"):
                policy_cfg.critic_obs_normalization = True
        self.algorithm.max_grad_norm = 1.0
