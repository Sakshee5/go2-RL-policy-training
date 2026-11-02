"""Small declarative policy configuration for research teleoperation bundles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

OBSERVATION_ADAPTERS = frozenset(("go2_locomotion_v1",))
ACTION_ADAPTERS = frozenset(("go2_joint_position_v1",))
_REQUIRED_KEYS = frozenset(("model", "observation_adapter", "action_adapter", "command_limits", "phase_period_s"))
COMMAND_AXES = ("vx", "vy", "yaw", "pitch", "roll", "height")
# Only direct --checkpoint selection uses these generic interface defaults.
DEFAULT_PHASE_PERIOD_S = 0.6
DEFAULT_COMMAND_LIMITS = ((-.75, 1.25), (-.4, .4), (-.75, .75),
                          (-.3, .3), (-.2, .2), (-.06, .06))


@dataclass(frozen=True)
class PolicyConfig:
    model: Path
    observation_adapter: str
    action_adapter: str
    command_limits: tuple[tuple[float, float], ...]
    phase_period_s: float


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _command_limits(value: object) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, dict) or set(value) != set(COMMAND_AXES):
        raise ValueError(f"command_limits must specify exactly {COMMAND_AXES}")
    ranges = []
    for axis in COMMAND_AXES:
        pair = value[axis]
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(_finite_number(bound) for bound in pair)
                or not pair[0] <= 0 <= pair[1]):
            raise ValueError(f"command_limits.{axis} must be a finite [min, max] containing zero")
        ranges.append((float(pair[0]), float(pair[1])))
    return tuple(ranges)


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
    phase_period = payload["phase_period_s"]
    if not _finite_number(phase_period) or phase_period <= 0:
        raise ValueError("phase_period_s must be finite and positive")
    return PolicyConfig(path.parent / model, observation_adapter, action_adapter,
                        _command_limits(payload["command_limits"]), float(phase_period))


def resolve_policy_config(
    *, gait: str | Path | None, checkpoint: str | Path | None
) -> PolicyConfig:
    """Load a gait YAML, or use a compatible 50-input TorchScript checkpoint."""

    if gait is not None:
        if checkpoint is not None:
            raise ValueError("Pass either --gait or --checkpoint, not both")
        return load_policy_config(gait)
    if checkpoint is None:
        raise ValueError("Pass --gait or --checkpoint")
    return PolicyConfig(Path(checkpoint), "go2_locomotion_v1", "go2_joint_position_v1",
                        DEFAULT_COMMAND_LIMITS, DEFAULT_PHASE_PERIOD_S)
