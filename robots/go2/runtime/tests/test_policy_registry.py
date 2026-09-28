from pathlib import Path

import torch

from dog_training_deploy.go2.policy_config import PolicyConfig
from dog_training_deploy.go2.policy_registry import make_policy_adapters
from dog_training_deploy.go2.posture_runtime import DEFAULT_JOINT_POS, PostureObservationBuilder


def test_registry_selects_v5_builder_and_joint_position_action_adapter():
    config = PolicyConfig(
        model=Path("model.ts"),
        observation_adapter="go2_posture_v5",
        action_adapter="go2_joint_position_v1",
    )

    builder, action_adapter = make_policy_adapters(
        config,
        default_joint_pos=torch.tensor(DEFAULT_JOINT_POS),
        action_scale=torch.full((12,), 0.25),
        device="cpu",
    )

    assert isinstance(builder, PostureObservationBuilder)
    assert torch.equal(
        action_adapter(torch.ones(1, 12)),
        torch.tensor(DEFAULT_JOINT_POS).unsqueeze(0) + 0.25,
    )
