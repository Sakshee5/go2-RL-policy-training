"""Small declarative policy configuration for research teleoperation bundles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

OBSERVATION_ADAPTERS = frozenset(("go2_posture_v5",))
ACTION_ADAPTERS = frozenset(("go2_joint_position_v1",))
_REQUIRED_KEYS = frozenset(("model", "observation_adapter", "action_adapter"))


@dataclass(frozen=True)
class PolicyConfig:
    model: Path
    observation_adapter: str
    action_adapter: str


def load_policy_config(path: str | Path) -> PolicyConfig:
    path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict) or set(payload) != _REQUIRED_KEYS:
        raise ValueError(f"{path} must contain exactly {sorted(_REQUIRED_KEYS)}")
    observation_adapter = payload["observation_adapter"]
    action_adapter = payload["action_adapter"]
    if observation_adapter not in OBSERVATION_ADAPTERS:
        raise ValueError(f"Unknown observation_adapter: {observation_adapter!r}")
    if action_adapter not in ACTION_ADAPTERS:
        raise ValueError(f"Unknown action_adapter: {action_adapter!r}")
    model = payload["model"]
    if not isinstance(model, str):
        raise ValueError("model must be a path string")
    return PolicyConfig(path.parent / model, observation_adapter, action_adapter)


def resolve_policy_config(
    *, policy_config: str | Path | None, checkpoint: str | Path | None
) -> PolicyConfig:
    """Load a bundle config, or retain the direct-checkpoint V5 research shortcut."""

    if policy_config is not None:
        if checkpoint is not None:
            raise ValueError("Pass either --policy-config or --checkpoint, not both")
        return load_policy_config(policy_config)
    if checkpoint is None:
        raise ValueError("Pass --policy-config or --checkpoint")
    return PolicyConfig(Path(checkpoint), "go2_posture_v5", "go2_joint_position_v1")
