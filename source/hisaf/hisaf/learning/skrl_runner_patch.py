"""Make skrl's Runner build the HiSAF registry model instead of its default MLP (skrl 1.4.3).

Training replaces skrl's SharedModel with a HiSAF registry model (``HISAF_MODEL_TYPE``, e.g.
``v8_full``). Play / eval / record must construct the same class before ``agent.load`` so the
state_dict keys match. This is the single shared implementation of the patch that used to be
copied into every entry script; it only touches ``skrl.utils.runner.torch.runner.Runner``.

Importing this module pulls in every HiSAF model family so their registry keys exist
(``hisaf.learning.models.registry`` only registers the V4-era keys by itself).
"""

from __future__ import annotations

import os

import hisaf.learning.models.hisaf_model_v8  # noqa: F401  (v8_full / v8_noroll, pulls v61 + v7)
import hisaf.learning.models.temporal_predictive_lstm_vel_token_goalfree  # noqa: F401  (bevsup goal-free keys)
from hisaf.learning.models.registry import make_hisaf_model

try:  # ray-observation baseline models (optional)
    import hisaf.learning.models.hisaf_model_ray  # noqa: F401
except Exception:  # pragma: no cover
    pass


def resolve_model_type(explicit: str | None = None) -> str | None:
    """Model type from an explicit argument, else HISAF_MODEL_TYPE / MODEL_TYPE."""
    if explicit:
        return str(explicit)
    return os.environ.get("HISAF_MODEL_TYPE") or os.environ.get("MODEL_TYPE") or None


def install_hisaf_registry_runner_patch(model_type: str | None = None, *, tag: str = "play") -> bool:
    """Patch ``Runner._generate_models`` so policy/value are the HiSAF registry model.

    Returns True when the patch is active. Honours the historical switches
    ``HISAF_USE_TRANSFORMER_MODEL=1`` (force on) and ``HISAF_DISABLE_REGISTRY_MODEL_PATCH=1``.
    """
    model_type = resolve_model_type(model_type)
    explicit_enable = os.environ.get("HISAF_USE_TRANSFORMER_MODEL", "0") == "1"
    if os.environ.get("HISAF_DISABLE_REGISTRY_MODEL_PATCH", "0") == "1":
        print(f"[HiSAF][{tag}] registry model patch disabled by HISAF_DISABLE_REGISTRY_MODEL_PATCH=1")
        return False
    if not model_type and not explicit_enable:
        print(f"[HiSAF][{tag}] registry model patch disabled: HISAF_MODEL_TYPE/MODEL_TYPE not set")
        return False
    if model_type:
        os.environ["HISAF_MODEL_TYPE"] = model_type
        os.environ["MODEL_TYPE"] = model_type
    else:
        os.environ.setdefault("HISAF_MODEL_TYPE", "temporal_predictive_transformer")

    from skrl.utils.runner.torch.runner import Runner

    if getattr(Runner._generate_models, "_hisaf_registry_patched", False):
        return True

    _orig_generate_models = Runner._generate_models

    def _make_model(env):
        mt = os.environ.get("HISAF_MODEL_TYPE", os.environ.get("MODEL_TYPE", "temporal_predictive_lstm"))
        model = make_hisaf_model(
            observation_space=env.observation_space,
            action_space=env.action_space,
            device=env.device,
            model_type=mt,
        )
        print(f"[HiSAF][{tag}] HISAF_MODEL_TYPE={mt} -> {model.__class__.__name__}")
        return model

    def _patched_generate_models(self, env, cfg):
        models = _orig_generate_models(self, env, cfg)
        if isinstance(models, dict) and "policy" in models and "value" in models:
            model = _make_model(env)
            models["policy"] = model
            models["value"] = model
            return models
        if isinstance(models, dict) and "agent" in models:
            agent_models = models["agent"]
            if isinstance(agent_models, dict) and "policy" in agent_models and "value" in agent_models:
                model = _make_model(env)
                agent_models["policy"] = model
                agent_models["value"] = model
                return models
        raise RuntimeError(f"[HiSAF][{tag}] unsupported skrl model structure: {type(models)}")

    _patched_generate_models._hisaf_registry_patched = True
    Runner._generate_models = _patched_generate_models
    print(f"[HiSAF][{tag}] installed HiSAF registry Runner model patch (model_type={model_type})")
    return True
