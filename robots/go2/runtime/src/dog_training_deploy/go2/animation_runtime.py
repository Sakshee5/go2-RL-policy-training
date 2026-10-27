"""Self-contained adapter for an exported Go2 marking animation bundle."""

from __future__ import annotations

import json
import math
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from .locomotion_runtime import ACTION_DIM, GO2_JOINT_IDS_MAP, projected_gravity_from_imu

ANIMATION_OBSERVATION_ADAPTER = "go2_marking_v1"
ANIMATION_ACTION_ADAPTER = "go2_marking_correction_v1"
JOINT_NAMES = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
FOOT_NAMES = ("FL", "FR", "RL", "RR")
SOURCE_SHA256 = "8d690c4796a5b006f44396eae67354a54afa4d940b7f319e834748956efbc5f0"
SOURCE_DURATION_S = 4.3
POLICY_DT_S = 0.02
ENTRY_HOLD_S = 0.5
EXIT_HOLD_S = 0.75
TIME_SCALE = 1.5
ACTION_SCALE = 0.25
STANDING_Q = (-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8)
JOINT_LIMITS = (
    (-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776),
    (-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776),
    (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776),
    (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776),
)
KP = (20.0, 20.0, 40.0) * 4
KD = (1.0, 1.0, 2.0) * 4
EFFORT_LIMITS = (23.5, 23.5, 45.0) * 4


@dataclass
class AnimationBundle:
    root: Path
    device: str
    policy: torch.jit.ScriptModule
    timestamps: np.ndarray
    reference_q: np.ndarray
    standing_q: torch.Tensor
    lower_limits: torch.Tensor
    upper_limits: torch.Tensor
    action_scale: float
    entry_hold_s: float
    exit_hold_s: float
    time_scale: float
    source_duration_s: float
    previous_action: torch.Tensor

    @classmethod
    def load(cls, root: Path, *, device: str) -> "AnimationBundle":
        root = root.expanduser().resolve()
        policy_yaml = root / "policy.yaml"
        metadata_path = root / "metadata.json"
        reference_path = root / "reference.npz"
        provenance_path = root / "provenance.json"
        if not all(path.is_file() for path in (policy_yaml, metadata_path, reference_path, provenance_path)):
            raise FileNotFoundError("animation bundle requires policy.yaml, metadata.json, reference.npz, and provenance.json")
        config = yaml.safe_load(policy_yaml.read_text())
        required = {"model", "observation_adapter", "action_adapter", "metadata", "reference"}
        if not isinstance(config, dict) or set(config) != required:
            raise ValueError("animation policy.yaml must contain the five marking bundle keys")
        if config["observation_adapter"] != ANIMATION_OBSERVATION_ADAPTER or config["action_adapter"] != ANIMATION_ACTION_ADAPTER:
            raise ValueError("unsupported animation adapter")
        if not all(isinstance(config[key], str) for key in required):
            raise ValueError("animation policy.yaml values must be strings")
        model_path = (root / config["model"]).resolve()
        if model_path != root / "model.ts":
            raise ValueError("animation policy.yaml must reference bundle-local model.ts")
        if (root / config["metadata"]).resolve() != metadata_path or (root / config["reference"]).resolve() != reference_path:
            raise ValueError("animation policy.yaml must reference bundle-local metadata.json and reference.npz")
        meta = json.loads(metadata_path.read_text())
        for key, expected in (("format_version", 1), ("obs_dim", 56), ("action_dim", 12), ("observation_normalization", "none"), ("source_sha256", SOURCE_SHA256)):
            if meta.get(key) != expected:
                raise ValueError(f"animation metadata {key!r} is invalid")
        if tuple(meta.get("joint_names", ())) != JOINT_NAMES:
            raise ValueError("animation metadata joint_names do not match the Go2 marking ABI")
        if tuple(meta.get("foot_names", ())) != FOOT_NAMES:
            raise ValueError("animation metadata foot_names do not match the Go2 marking ABI")
        _validate_exact_metadata(meta)
        provenance = json.loads(provenance_path.read_text())
        if not isinstance(provenance, dict) or provenance.get("source_sha256") != SOURCE_SHA256:
            raise ValueError("animation provenance does not match the frozen source hash")
        if hashlib.sha256(reference_path.read_bytes()).hexdigest() != SOURCE_SHA256:
            raise ValueError("animation reference.npz does not match metadata source_sha256")
        z = np.load(reference_path, allow_pickle=False)
        if int(z["format_version"]) != 1 or str(z["robot_id"]) != "go2":
            raise ValueError("animation reference has invalid format_version or robot_id")
        names = tuple(str(x) for x in z["joint_names"])
        if set(names) != set(JOINT_NAMES) or len(names) != ACTION_DIM:
            raise ValueError("animation reference has invalid joint_names")
        if tuple(str(x) for x in z["foot_names"]) != FOOT_NAMES:
            raise ValueError("animation reference has invalid foot_names")
        timestamps = np.asarray(z["timestamps"], dtype=np.float64)
        q_source = np.asarray(z["joint_positions"], dtype=np.float32)
        if timestamps.ndim != 1 or q_source.shape != (len(timestamps), ACTION_DIM) or len(timestamps) < 2:
            raise ValueError("animation reference has invalid timestamps or joint_positions")
        if not np.all(np.isfinite(timestamps)) or not np.all(np.diff(timestamps) > 0) or not np.all(np.isfinite(q_source)):
            raise ValueError("animation reference must be finite with increasing timestamps")
        if timestamps[0] != 0.0 or timestamps[-1] != SOURCE_DURATION_S:
            raise ValueError("animation reference timestamps must span [0, 4.3]")
        source_indexes = [names.index(name) for name in JOINT_NAMES]
        reference_q = q_source[:, source_indexes]
        standing_q_array = np.asarray(meta["standing_q"], dtype=np.float64)
        limits = np.asarray(meta["joint_limits"], dtype=np.float64)
        if standing_q_array.shape != (ACTION_DIM,) or not np.all(np.isfinite(standing_q_array)) or limits.shape != (ACTION_DIM, 2) or not np.all(np.isfinite(limits)) or not np.all(limits[:, 0] < limits[:, 1]):
            raise ValueError("animation metadata has invalid standing_q or joint_limits")
        standing_q = torch.tensor(standing_q_array, dtype=torch.float32, device=device)
        scale = float(meta["action_scale"])
        policy = torch.jit.load(str(model_path), map_location=device)
        policy.eval()
        return cls(root, device, policy, timestamps, reference_q, standing_q, torch.tensor(limits[:, 0], dtype=torch.float32, device=device), torch.tensor(limits[:, 1], dtype=torch.float32, device=device), scale, float(meta["entry_hold_s"]), float(meta["exit_hold_s"]), float(meta["time_scale"]), float(meta["source_duration"]), torch.zeros(ACTION_DIM, dtype=torch.float32, device=device))

    def reset(self) -> None:
        """The exported v1 actor has no history; retained as an explicit boundary."""
        self.previous_action.zero_()

    def infer(self, low_state, elapsed_s: float) -> torch.Tensor:
        if not math.isfinite(elapsed_s):
            raise ValueError("animation elapsed time must be finite")
        playback_s = self.source_duration_s * self.time_scale
        phase = min(1.0, max(0.0, (elapsed_s - self.entry_hold_s) / playback_s))
        source_time = phase * self.source_duration_s
        ref = torch.tensor(np.array([np.interp(source_time, self.timestamps, self.reference_q[:, i]) for i in range(ACTION_DIM)]), dtype=torch.float32, device=self.device)
        gyro = torch.tensor(list(low_state.imu_state.gyroscope[:3]), dtype=torch.float32, device=self.device)
        quat = torch.tensor(list(low_state.imu_state.quaternion[:4]), dtype=torch.float32, device=self.device)
        q = torch.tensor([low_state.motor_state[i].q for i in GO2_JOINT_IDS_MAP], dtype=torch.float32, device=self.device)
        dq = torch.tensor([low_state.motor_state[i].dq for i in GO2_JOINT_IDS_MAP], dtype=torch.float32, device=self.device)
        pieces = (gyro, projected_gravity_from_imu(quat), q - ref, dq * 0.05, self.previous_action, torch.tensor((math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)), device=self.device), ref - self.standing_q)
        obs = torch.cat(pieces).unsqueeze(0)
        if obs.shape != (1, 56) or not torch.isfinite(obs).all():
            raise ValueError("animation LowState produced invalid observation")
        raw = self.policy(obs)
        if isinstance(raw, dict):
            raw = raw.get("actions")
        if not isinstance(raw, torch.Tensor) or raw.shape != (1, ACTION_DIM) or not torch.isfinite(raw).all():
            raise ValueError("animation policy produced invalid action")
        target = ref + self.action_scale * raw[0].clamp(-1.0, 1.0)
        self.previous_action.copy_(raw[0].clamp(-1.0, 1.0))
        target = torch.maximum(torch.minimum(target, self.upper_limits), self.lower_limits)
        if not torch.isfinite(target).all():
            raise ValueError("animation policy produced invalid joint targets")
        return target


def _validate_exact_metadata(meta: dict) -> None:
    expected = {
        "standing_q": STANDING_Q,
        "joint_limits": JOINT_LIMITS,
        "kp": KP,
        "kd": KD,
        "effort_limits": EFFORT_LIMITS,
        "action_scale": ACTION_SCALE,
        "policy_dt": POLICY_DT_S,
        "entry_hold_s": ENTRY_HOLD_S,
        "exit_hold_s": EXIT_HOLD_S,
        "time_scale": TIME_SCALE,
        "source_duration": SOURCE_DURATION_S,
    }
    for key, values in expected.items():
        actual = np.asarray(meta.get(key), dtype=np.float32)
        wanted = np.asarray(values, dtype=np.float32)
        if actual.shape != wanted.shape or not np.array_equal(actual, wanted):
            raise ValueError(f"animation metadata {key!r} does not match the frozen marking contract")
