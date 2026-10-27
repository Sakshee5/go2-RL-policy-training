from pathlib import Path

import pytest

from dog_training_deploy.go2.policy_config import load_policy_config


def test_policy_config_resolves_a_bundle_local_model_and_known_adapters(tmp_path: Path):
    """Resolve models relative to their bundle so launching from another working directory loads the intended actor."""
    bundle = tmp_path / "go2-trot-v3"
    bundle.mkdir()
    model = bundle / "model.ts"
    model.touch()
    config = bundle / "policy.yaml"
    config.write_text(
        "model: model.ts\n"
        "observation_adapter: go2_locomotion_v1\n"
        "action_adapter: go2_joint_position_v1\n"
    )

    loaded = load_policy_config(config)

    assert loaded.model == model
    assert loaded.observation_adapter == "go2_locomotion_v1"
    assert loaded.action_adapter == "go2_joint_position_v1"


def test_policy_config_rejects_unknown_observation_adapter(tmp_path: Path):
    """Reject unknown adapter identifiers instead of running a model against an unsupported observation contract."""
    config = tmp_path / "policy.yaml"
    config.write_text(
        "model: model.ts\n"
        "observation_adapter: arbitrary_python_path\n"
        "action_adapter: go2_joint_position_v1\n"
    )

    with pytest.raises(ValueError, match="observation_adapter"):
        load_policy_config(config)
