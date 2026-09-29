import json
import hashlib
import shutil
from go2_description import marking_reference
from types import SimpleNamespace

import pytest
import torch
import yaml

from dog_training_deploy.cli.keyboard_command import KeyboardCommandSource
from dog_training_deploy.go2.animation_runtime import (
    AnimationBundle,
    EFFORT_LIMITS,
    EXIT_HOLD_S,
    FOOT_NAMES,
    JOINT_LIMITS,
    JOINT_NAMES,
    KD,
    KP,
    POLICY_DT_S,
    SOURCE_DURATION_S,
    SOURCE_SHA256,
    STANDING_Q,
    TIME_SCALE,
)


class ConstantActor(torch.nn.Module):
    def forward(self, obs):
        return torch.full((obs.shape[0], 12), 2.0, dtype=obs.dtype)


def make_bundle(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    torch.jit.script(ConstantActor()).save(str(root / "model.ts"))
    standing = list(STANDING_Q)
    limits = [list(x) for x in JOINT_LIMITS]
    (root / "policy.yaml").write_text(yaml.safe_dump({
        "model": "model.ts", "observation_adapter": "go2_marking_v1",
        "action_adapter": "go2_marking_correction_v1", "metadata": "metadata.json",
        "reference": "reference.npz",
    }))
    (root / "metadata.json").write_text(json.dumps({
        "format_version": 1, "obs_dim": 56, "action_dim": 12,
        "observation_normalization": "none", "joint_names": list(JOINT_NAMES),
        "foot_names": list(FOOT_NAMES), "standing_q": standing,
        "joint_limits": limits, "kp": list(KP), "kd": list(KD),
        "effort_limits": list(EFFORT_LIMITS), "action_scale": 0.25,
        "policy_dt": POLICY_DT_S, "entry_hold_s": 0.5, "exit_hold_s": EXIT_HOLD_S,
        "time_scale": TIME_SCALE, "source_duration": SOURCE_DURATION_S,
        "source_sha256": SOURCE_SHA256,
    }))
    # Use the frozen source artifact so the fixture exercises the complete ABI/hash gate.
    source = marking_reference()
    shutil.copy2(source, root / "reference.npz")
    provenance = {"source_sha256": SOURCE_SHA256, "model_sha256": hashlib.sha256((root / "model.ts").read_bytes()).hexdigest()}
    (root / "provenance.json").write_text(json.dumps(provenance))
    return root


def state():
    motors = [SimpleNamespace(q=float(i), dq=0.0) for i in range(20)]
    return SimpleNamespace(imu_state=SimpleNamespace(gyroscope=[0.0] * 3, quaternion=[1.0, 0.0, 0.0, 0.0]), motor_state=motors)


def test_synthetic_bundle_loads_frozen_reference_and_clips_actor_action(tmp_path):
    """Run a loaded bundle with an oversized action; inference must yield finite motor targets and bounded feedback history."""
    bundle = AnimationBundle.load(make_bundle(tmp_path), device="cpu")
    target = bundle.infer(state(), 0.5)
    assert target.shape == (12,)
    assert target.dtype is torch.float32
    assert torch.isfinite(target).all()
    assert torch.allclose(bundle.previous_action, torch.ones(12))


def test_runtime_reset_clears_previous_action_and_invalid_policy_output_is_rejected(tmp_path):
    """Clear previous-action history on reset and reject invalid outputs before a caller can send motor targets."""
    bundle = AnimationBundle.load(make_bundle(tmp_path), device="cpu")
    bundle.infer(state(), 1.0)
    bundle.reset()
    assert torch.count_nonzero(bundle.previous_action) == 0

    class Bad(torch.nn.Module):
        def forward(self, obs):
            return torch.full((obs.shape[0], 11), float("nan"))

    bundle.policy = torch.jit.script(Bad())
    with pytest.raises(ValueError, match="invalid action"):
        bundle.infer(state(), 1.0)


@pytest.mark.parametrize("key,value", [("policy_dt", 0.01), ("time_scale", 2.0), ("source_duration", 4.0), ("action_scale", 0.5), ("kp", [1.0] * 12)])
def test_loader_rejects_frozen_metadata_mismatch(tmp_path, key, value):
    """Reject mismatched timing, gains and action scale because this runtime only implements the frozen marking contract."""
    root = make_bundle(tmp_path)
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata[key] = value
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="metadata"):
        AnimationBundle.load(root, device="cpu")


def test_loader_rejects_provenance_hash_mismatch(tmp_path):
    """Reject reference provenance that disagrees with the bundle so a policy cannot silently play a different motion."""
    root = make_bundle(tmp_path)
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["source_sha256"] = "0" * 64
    provenance_path.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="provenance"):
        AnimationBundle.load(root, device="cpu")


def test_keyboard_flushes_buffered_terminal_events_and_blocks_movement_outside_walk():
    """Drop buffered transition keys and suppress movement during animation so keyboard input cannot fight playback."""
    command = torch.zeros(6)
    limits = torch.tensor([[-1.0, 1.0]] * 6)
    keyboard = KeyboardCommandSource(command, limits)
    keyboard._apply_key("w")
    assert keyboard.snapshot()[0] > 0
    keyboard._apply_key("m")
    keyboard._apply_key("b")
    assert {event.key for event in keyboard.drain_events()} == {"m", "b"}
    keyboard._apply_key("m")
    keyboard.advance_epoch(4)
    assert keyboard.drain_events() == []
    keyboard.set_movement_enabled(False)
    before = keyboard.snapshot()
    keyboard._apply_key("w")
    assert torch.equal(keyboard.snapshot(), before)
