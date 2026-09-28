"""Allowlisted adapters used by small research policy bundles."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .policy_config import PolicyConfig
from .posture_runtime import (
    PostureObservationBuilder,
    process_raw_action,
)


def make_policy_adapters(
    config: PolicyConfig,
    *,
    default_joint_pos: torch.Tensor,
    action_scale: torch.Tensor,
    device: str,
) -> tuple[PostureObservationBuilder, Callable[[torch.Tensor], torch.Tensor]]:
    builder_cls = {
        "go2_posture_v5": PostureObservationBuilder,
    }[config.observation_adapter]
    builder = builder_cls(default_joint_pos=default_joint_pos, device=device)

    def joint_position_action(raw_action: torch.Tensor) -> torch.Tensor:
        return process_raw_action(
            raw_action,
            action_scale=action_scale,
            default_joint_pos=default_joint_pos,
        )

    return builder, joint_position_action
