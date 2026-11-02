import json
import hashlib
import shutil
from go2_description import marking_reference
from types import SimpleNamespace

import pytest
import torch
import yaml

from dog_training_deploy.cli.keyboard_command import KeyboardCommandSource
from dog_training_deploy.go2.animation_runtime import AnimationBundle
from go2_description import FOOT_NAMES, JOINT_NAMES, JOINT_LIMITS
from robot_types.reference_policy import EFFORT_LIMITS, KD, KP, STANDING_Q



SOURCE_DURATION_S = 4.3
TIME_SCALE = 1.5
SOURCE_SHA256 = hashlib.sha256(marking_reference().read_bytes()).hexdigest()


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
        "model": "model.ts", "observation_adapter": "go2_reference_v1",
        "action_adapter": "go2_reference_correction_v1", "metadata": "metadata.json",
        "reference": "reference.npz",
    }))
    (root / "metadata.json").write_text(json.dumps({
        "format_version": 1, "obs_dim": 56, "action_dim": 12,
        "action_name": "marking", "playback_mode": "once",
        "observation_normalization": "none", "joint_names": list(JOINT_NAMES),
        "foot_names": list(FOOT_NAMES), "standing_q": standing,
        "joint_limits": limits, "kp": list(KP), "kd": list(KD),
        "effort_limits": list(EFFORT_LIMITS), "action_scale": 0.25,
        "policy_dt": 0.02, "entry_hold_s": 0.5, "exit_hold_s": 0.75,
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


@pytest.mark.parametrize("key,value", [("policy_dt", 0.01), ("time_scale", 0.0), ("source_duration", 4.0), ("action_scale", 0.5), ("kp", [1.0] * 12)])
def test_loader_rejects_frozen_metadata_mismatch(tmp_path, key, value):
    """Reject mismatched timing, gains and action scale against the shared reference-policy contract."""
    root = make_bundle(tmp_path)
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata[key] = value
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="policy|duration|time_scale"):
        AnimationBundle.load(root, device="cpu")


def test_loader_rejects_provenance_hash_mismatch(tmp_path):
    """Reject reference provenance that disagrees with the bundle so a policy cannot silently play a different motion."""
    root = make_bundle(tmp_path)
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["source_sha256"] = "0" * 64
    provenance_path.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="source hash"):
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


def make_generic_bundle(tmp_path, *, cyclic=False):
    import numpy as np

    root = make_bundle(tmp_path)
    policy_path = root / 'policy.yaml'
    config = yaml.safe_load(policy_path.read_text())
    config.update(observation_adapter='go2_reference_v1', action_adapter='go2_reference_correction_v1')
    policy_path.write_text(yaml.safe_dump(config))
    reference = root / 'reference.npz'
    with np.load(reference, allow_pickle=False) as source:
        values = {key: source[key] for key in source.files}
    values['timestamps'] = values['timestamps'] * (1.4 / SOURCE_DURATION_S)
    np.savez_compressed(reference, **values)
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    meta_path = root / 'metadata.json'
    meta = json.loads(meta_path.read_text())
    meta.update(action_name='tap', playback_mode='cyclic' if cyclic else 'once',
                source_duration=1.4, time_scale=1., source_sha256=digest,
                cycle_count=3 if cyclic else 1, cycle_hold_s=.3 if cyclic else 0.)
    meta_path.write_text(json.dumps(meta))
    provenance_path = root / 'provenance.json'
    provenance = json.loads(provenance_path.read_text())
    provenance['source_sha256'] = digest
    provenance_path.write_text(json.dumps(provenance))
    return root


def test_named_reference_bundle_loads_its_own_hash_and_timing(tmp_path):
    bundle = AnimationBundle.load(make_generic_bundle(tmp_path), device='cpu')
    assert bundle.action_name == 'tap'
    assert bundle.duration_s == pytest.approx(2.65)
    assert torch.isfinite(bundle.infer(state(), .5)).all()
    with pytest.raises(ValueError, match='cyclic'):
        bundle.set_cycles(2)


def test_cyclic_runtime_wraps_reference_and_keeps_previous_action(tmp_path):
    bundle = AnimationBundle.load(make_generic_bundle(tmp_path, cyclic=True), device='cpu')
    assert bundle.duration_s == pytest.approx(.5 + 3 * 1.7 + .75)
    first = bundle.infer(state(), .7)
    later = bundle.infer(state(), 2.4)
    assert torch.allclose(first, later, atol=1e-6)
    assert torch.count_nonzero(bundle.previous_action) == 12
    bundle.set_cycles(2)
    assert bundle.duration_s == pytest.approx(.5 + 2 * 1.7 + .75)


def test_reference_bundle_rejects_model_hash_mismatch(tmp_path):
    root = make_generic_bundle(tmp_path)
    provenance_path = root / 'provenance.json'
    provenance = json.loads(provenance_path.read_text())
    provenance['model_sha256'] = '0' * 64
    provenance_path.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match='model'):
        AnimationBundle.load(root, device='cpu')


@pytest.mark.parametrize("scale", [.35, .4])
def test_v2_bundle_uses_extended_range_and_v1_rejects_it(tmp_path, scale):
    root=make_bundle(tmp_path)
    policy=yaml.safe_load((root/'policy.yaml').read_text())
    policy.update(observation_adapter='go2_reference_v1',action_adapter='go2_reference_correction_v2')
    (root/'policy.yaml').write_text(yaml.safe_dump(policy))
    meta=json.loads((root/'metadata.json').read_text())
    meta.update(action_name='tap',playback_mode='once',action_scale=scale)
    (root/'metadata.json').write_text(json.dumps(meta))
    bundle=AnimationBundle.load(root,device='cpu')
    expected=torch.tensor(STANDING_Q)+scale
    torch.testing.assert_close(bundle.infer(state(),0.),expected)
    assert bundle.action_scale==scale
    policy['action_adapter']='go2_reference_correction_v1'
    (root/'policy.yaml').write_text(yaml.safe_dump(policy))
    with pytest.raises(ValueError):AnimationBundle.load(root,device='cpu')


def test_removed_marking_adapter_is_rejected(tmp_path):
    root = make_bundle(tmp_path)
    manifest = yaml.safe_load((root / "policy.yaml").read_text())
    manifest.update(observation_adapter="go2_marking_v1", action_adapter="go2_marking_correction_v1")
    (root / "policy.yaml").write_text(yaml.safe_dump(manifest))
    with pytest.raises(ValueError, match="unsupported animation adapter"):
        AnimationBundle.load(root, device="cpu")


def test_selected_marking_policy_uses_named_contract_without_changing_actor():
    from go2_description import repository_root
    root = repository_root() / "policies/go2/marking-v1"
    bundle = AnimationBundle.load(root, device="cpu")
    assert bundle.action_name == "marking"
    assert bundle.duration_s == pytest.approx(7.7)
    assert hashlib.sha256((root / "model.ts").read_bytes()).hexdigest() == "d3289252f9e5958fdc60b098f78dfdeed6b4e61dc836cee72a94695e5067b41f"
