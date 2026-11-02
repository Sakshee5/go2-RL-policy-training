"""Allowlisted adapters used by small research policy bundles."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .policy_config import PolicyConfig
from .locomotion_runtime import (
    LocomotionObservationBuilder,
    process_raw_action,
)


def make_policy_adapters(
    config: PolicyConfig,
    *,
    default_joint_pos: torch.Tensor,
    action_scale: torch.Tensor,
    device: str,
) -> tuple[LocomotionObservationBuilder, Callable[[torch.Tensor], torch.Tensor]]:
    builder_cls = {
        "go2_locomotion_v1": LocomotionObservationBuilder,
    }[config.observation_adapter]
    builder = builder_cls(default_joint_pos=default_joint_pos, device=device,
                          phase_period_s=config.phase_period_s)

    def joint_position_action(raw_action: torch.Tensor) -> torch.Tensor:
        return process_raw_action(
            raw_action,
            action_scale=action_scale,
            default_joint_pos=default_joint_pos,
        )

    return builder, joint_position_action
