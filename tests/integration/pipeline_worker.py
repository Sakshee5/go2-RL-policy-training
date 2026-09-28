"""Executed in each installed environment, never importing another environment's source."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np


def synthetic_state():
    # Unitree DDS motor order differs from the policy's joint order.
    return SimpleNamespace(
        imu_state=SimpleNamespace(gyroscope=[0.2, -0.3, 0.4], quaternion=[0.0, 1.0, 0.0, 0.0]),
        motor_state=[SimpleNamespace(q=0.12 * i - 0.9, dq=0.13 * i - 1.1) for i in range(20)],
    )


def export(directory):
    import torch
    from go2_description import marking_reference
    from go2_rl_skills_v1.marking.export import export_marking_policy
    from go2_rl_skills_v1.marking.abi import build_observation, action_targets

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Every observation component affects the actions, including history and phase.
            self.register_buffer("weight", torch.sin(torch.arange(12 * 56).reshape(12, 56).float()) * 0.2)
            self.register_buffer("bias", torch.linspace(-1.2, 1.2, 12))

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return obs @ self.weight.T + self.bias

    actor = Actor().eval()
    bundle = export_marking_policy(actor, directory / "bundle", marking_reference())
    metadata = json.loads((bundle / "metadata.json").read_text())
    with np.load(bundle / "reference.npz", allow_pickle=False) as reference:
        names = reference["joint_names"].tolist()
        q_reference = reference["joint_positions"][:, [names.index(name) for name in metadata["joint_names"]]]
        timestamps = reference["timestamps"]
    state = synthetic_state()
    # Independent literal mapping catches an accidental change in deployment indexing.
    order = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
    q = np.array([state.motor_state[i].q for i in order])
    dq = np.array([state.motor_state[i].dq for i in order])
    previous = np.zeros(12, dtype=np.float32)
    cases = []
    for elapsed in [-0.1, 0.0, 0.5, 0.73, 1.8, 4.2, 6.95, 8.0]:
        phase = np.clip((elapsed - metadata["entry_hold_s"]) / (metadata["source_duration"] * metadata["time_scale"]), 0, 1)
        ref = np.array([np.interp(phase * metadata["source_duration"], timestamps, q_reference[:, i]) for i in range(12)], dtype=np.float32)
        # The supplied quaternion is a half turn about x: world down becomes body up.
        obs = build_observation(state.imu_state.gyroscope, [0, 0, 1], q, dq, previous, ref, phase)
        raw = obs @ actor.weight.numpy().T + actor.bias.numpy()
        expected = action_targets(raw, ref)
        previous = np.clip(raw, -1, 1)
        cases.append({"elapsed": elapsed, "target": expected.tolist(), "action": previous.tolist()})
    (directory / "expected.json").write_text(json.dumps(cases))


def marking(directory):
    from dog_training_deploy.go2.animation_runtime import AnimationBundle
    bundle = AnimationBundle.load(directory / "bundle", device="cpu")
    for case in json.loads((directory / "expected.json").read_text()):
        target = bundle.infer(synthetic_state(), case["elapsed"])
        np.testing.assert_allclose(target.detach().numpy(), case["target"], atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(bundle.previous_action.numpy(), case["action"], atol=2e-6, rtol=2e-6)
    bundle.reset()
    assert not bundle.previous_action.count_nonzero()


def shipped(root):
    import torch
    from dog_training_deploy.go2.animation_runtime import AnimationBundle
    from dog_training_deploy.go2.posture_runtime import load_posture_policy, PostureObservationBuilder, extract_action_tensor, process_raw_action
    marking_bundle = AnimationBundle.load(root / "policies/go2/marking-v1", device="cpu")
    for elapsed in [0.0, 1.0, 4.0, 8.0]:
        target = marking_bundle.infer(synthetic_state(), elapsed)
        assert target.shape == (12,) and torch.isfinite(target).all()
    bundle = load_posture_policy(root / "policies/go2/posture_control/model_12596.ts", device="cpu")
    builder = PostureObservationBuilder(default_joint_pos=bundle.default_joint_pos, device="cpu")
    with torch.inference_mode():
        for _ in range(3):
            obs = builder.build(synthetic_state(), torch.zeros(6))
            assert obs.shape == (1, 50)
            action = extract_action_tensor(bundle.policy(obs))
            assert action.shape == (1, 12) and torch.isfinite(action).all()
            target = process_raw_action(action, action_scale=bundle.action_scale, default_joint_pos=bundle.default_joint_pos)
            assert target.shape == (1, 12) and torch.isfinite(target).all()
            builder.update_last_action(action)
    bundle.close()
    assert not any(name.startswith("unitree_sdk2py") for name in sys.modules), "Inference should not import the DDS SDK"


def assets(root):
    import mujoco
    from go2_description import GO2_XML, JOINT_NAMES, marking_reference, repository_root
    from robot_contracts import motion, serialization, reference, policy
    assert repository_root() == root
    assert marking_reference().is_file()
    model = mujoco.MjModel.from_xml_path(str(GO2_XML))
    # The shared raw description has no actuators; consumers provide those overlays.
    assert model.njnt == 13 and model.nq == 19 and model.nmesh == 16
    for name in JOINT_NAMES:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0, name


if __name__ == "__main__":
    operation, directory, root = sys.argv[1:]
    {"export": export, "marking": marking, "shipped": shipped, "assets": assets}[operation](Path(root if operation in {"shipped", "assets"} else directory))
    print(f"PASS {operation}")
