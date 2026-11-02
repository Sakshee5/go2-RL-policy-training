"""Portable bundle checks with a deterministic fake actor."""

from __future__ import annotations

import hashlib
import json
from go2_description import marking_reference
from robot_types.reference_policy import ReferencePlaybackCfg
from dataclasses import asdict

import torch
import pytest
import yaml

from go2_rl_skills_v1.task_families.reference_tracking.export import export_reference_policy, load_checkpoint_actor


REFERENCE = marking_reference()


class FakeActor(torch.nn.Module):
    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return observation[:, :12] * 0.1


def test_fake_actor_export_is_self_contained_and_script_parity_holds(tmp_path):
    """Reload an exported actor and reference; a portable bundle must preserve inference and the motion it was trained against."""
    output = export_reference_policy(FakeActor(), tmp_path / "bundle", REFERENCE, action_name="marking",
        timing=ReferencePlaybackCfg(source_duration=4.3, time_scale=1.5))

    assert output == tmp_path / "bundle"
    assert {path.name for path in output.iterdir()} == {
        "policy.yaml", "model.ts", "metadata.json", "reference.npz", "provenance.json"
    }
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["format_version"] == 1
    assert metadata["obs_dim"] == 56 and metadata["action_dim"] == 12
    assert metadata["observation_normalization"] == "none"
    assert metadata["source_sha256"] == hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    assert (output / "reference.npz").read_bytes() == REFERENCE.read_bytes()
    actor = torch.jit.load(str(output / "model.ts"), map_location="cpu")
    observation = torch.arange(112, dtype=torch.float32).reshape(2, 56)
    assert torch.allclose(actor(observation), FakeActor()(observation))


def test_export_rejects_wrong_actor_output_shape_before_writing_bundle(tmp_path):
    """Reject an actor with missing motor outputs before leaving a deployable-looking partial bundle."""
    class BadActor(torch.nn.Module):
        def forward(self, observation: torch.Tensor) -> torch.Tensor:
            return observation[:, :11]

    destination = tmp_path / "bad-bundle"
    try:
        export_reference_policy(BadActor(), destination, REFERENCE, action_name="marking",
        timing=ReferencePlaybackCfg(source_duration=4.3, time_scale=1.5))
    except ValueError as error:
        assert "Nx12" in str(error)
    else:
        raise AssertionError("wrong action dimension was accepted")
    assert not destination.exists()


def test_actual_mjlab_dump_yaml_config_with_tuple_tags_loads_and_exports(tmp_path):
    """Export from real MJLab checkpoint/config serialization; tuple tags previously blocked the training-to-deployment handoff."""
    from mjlab.utils.os import dump_yaml
    from tensordict import TensorDict
    from rsl_rl.models import MLPModel
    from go2_rl_skills_v1.tasks.go2.marking import go2_marking_rl_cfg

    saved = asdict(go2_marking_rl_cfg())
    agent_config = tmp_path / "agent.yaml"
    dump_yaml(agent_config, saved)
    actor_cfg = saved["actor"]
    actor = MLPModel(
        TensorDict({"actor": torch.zeros(1, 56)}, batch_size=[1]),
        {"actor": ["actor"]}, "actor", 12,
        hidden_dims=actor_cfg["hidden_dims"], activation=actor_cfg["activation"],
        obs_normalization=actor_cfg["obs_normalization"], distribution_cfg=actor_cfg["distribution_cfg"],
    )
    checkpoint = tmp_path / "model.pt"
    torch.save({"actor_state_dict": actor.state_dict()}, checkpoint)

    exported = load_checkpoint_actor(checkpoint, agent_config)
    bundle = export_reference_policy(exported, tmp_path / "bundle", REFERENCE, action_name="marking",
        timing=ReferencePlaybackCfg(source_duration=4.3, time_scale=1.5))
    assert torch.jit.load(str(bundle / "model.ts"))(torch.zeros(2, 56)).shape == (2, 12)


def test_checkpoint_loader_rejects_unknown_python_yaml_tag(tmp_path):
    """Reject executable YAML tags so loading model configuration cannot execute arbitrary Python."""
    config = tmp_path / "malicious.yaml"
    config.write_text("!!python/object/apply:os.system ['false']\n")
    checkpoint = tmp_path / "model.pt"
    torch.save({"actor_state_dict": {}}, checkpoint)

    with pytest.raises(yaml.constructor.ConstructorError):
        load_checkpoint_actor(checkpoint, config)
