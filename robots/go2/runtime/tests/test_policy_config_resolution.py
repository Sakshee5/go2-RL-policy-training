from pathlib import Path

from dog_training_deploy.go2.policy_config import resolve_policy_config


def test_explicit_policy_config_takes_the_bundle_model(tmp_path: Path):
    config = tmp_path / "policy.yaml"
    config.write_text(
        "model: model.ts\n"
        "observation_adapter: go2_posture_v5\n"
        "action_adapter: go2_joint_position_v1\n"
    )

    loaded = resolve_policy_config(policy_config=config, checkpoint=None)

    assert loaded.model == tmp_path / "model.ts"
    assert loaded.observation_adapter == "go2_posture_v5"


def test_legacy_checkpoint_uses_the_v5_adapter():
    loaded = resolve_policy_config(policy_config=None, checkpoint=Path("custom.ts"))

    assert loaded.model == Path("custom.ts")
    assert loaded.observation_adapter == "go2_posture_v5"
    assert loaded.action_adapter == "go2_joint_position_v1"
