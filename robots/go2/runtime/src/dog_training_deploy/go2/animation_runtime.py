"""Self-contained adapter for versioned Go2 reference-correction action bundles."""

from __future__ import annotations

import json
import math
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import yaml
from robot_types.reference_policy import (
    ReferencePlaybackCfg,
    validate_reference_policy_metadata,
)

from .locomotion_runtime import (
    ACTION_DIM,
    GO2_JOINT_IDS_MAP,
    projected_gravity_from_imu,
)

from go2_description import JOINT_NAMES, FOOT_NAMES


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
    previous_action: torch.Tensor
    action_name: str
    playback_mode: str
    timing: ReferencePlaybackCfg

    @property
    def duration_s(self) -> float:
        return self.timing.episode_duration_s

    def set_cycles(self, cycles: int) -> None:
        if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
            raise ValueError("cycles must be a positive integer")
        if cycles != 1 and self.playback_mode != "cyclic":
            raise ValueError("repetition requires a cyclic action bundle")
        self.timing = replace(self.timing, cycle_count=cycles)

    @classmethod
    def load(cls, root: Path, *, device: str) -> "AnimationBundle":
        root = root.expanduser().resolve()
        policy_yaml = root / "policy.yaml"
        metadata_path = root / "metadata.json"
        reference_path = root / "reference.npz"
        provenance_path = root / "provenance.json"
        if not all(
            path.is_file()
            for path in (policy_yaml, metadata_path, reference_path, provenance_path)
        ):
            raise FileNotFoundError(
                "animation bundle requires policy.yaml, metadata.json, reference.npz, and provenance.json"
            )
        config = yaml.safe_load(policy_yaml.read_text())
        required = {
            "model",
            "observation_adapter",
            "action_adapter",
            "metadata",
            "reference",
        }
        if not isinstance(config, dict) or set(config) != required:
            raise ValueError(
                "animation policy.yaml must contain the five action bundle keys"
            )
        adapters = (config["observation_adapter"], config["action_adapter"])
        generic = adapters[0] == "go2_reference_v1" and adapters[1] in (
            "go2_reference_correction_v1",
            "go2_reference_correction_v2",
        )
        if not generic:
            raise ValueError("unsupported animation adapter")
        if not all(isinstance(config[key], str) for key in required):
            raise ValueError("animation policy.yaml values must be strings")
        model_path = (root / config["model"]).resolve()
        if model_path != root / "model.ts":
            raise ValueError(
                "animation policy.yaml must reference bundle-local model.ts"
            )
        if (root / config["metadata"]).resolve() != metadata_path or (
            root / config["reference"]
        ).resolve() != reference_path:
            raise ValueError(
                "animation policy.yaml must reference bundle-local metadata.json and reference.npz"
            )
        meta = json.loads(metadata_path.read_text())
        provenance = json.loads(provenance_path.read_text())
        validated = validate_reference_policy_metadata(
            meta, reference_path, provenance, action_adapter=adapters[1]
        )
        if (
            provenance.get("model_sha256")
            != hashlib.sha256(model_path.read_bytes()).hexdigest()
        ):
            raise ValueError("animation model does not match provenance model_sha256")
        z = np.load(reference_path, allow_pickle=False)
        if int(z["format_version"]) != 1 or str(z["robot_id"]) != "go2":
            raise ValueError(
                "animation reference has invalid format_version or robot_id"
            )
        names = tuple(str(x) for x in z["joint_names"])
        if set(names) != set(JOINT_NAMES) or len(names) != ACTION_DIM:
            raise ValueError("animation reference has invalid joint_names")
        if tuple(str(x) for x in z["foot_names"]) != FOOT_NAMES:
            raise ValueError("animation reference has invalid foot_names")
        timestamps = np.asarray(z["timestamps"], dtype=np.float64)
        q_source = np.asarray(z["joint_positions"], dtype=np.float32)
        if (
            timestamps.ndim != 1
            or q_source.shape != (len(timestamps), ACTION_DIM)
            or len(timestamps) < 2
        ):
            raise ValueError(
                "animation reference has invalid timestamps or joint_positions"
            )
        if (
            not np.all(np.isfinite(timestamps))
            or not np.all(np.diff(timestamps) > 0)
            or not np.all(np.isfinite(q_source))
        ):
            raise ValueError(
                "animation reference must be finite with increasing timestamps"
            )
        duration = float(meta["source_duration"])
        if timestamps[0] != 0.0 or not math.isclose(
            timestamps[-1], duration, abs_tol=1e-6
        ):
            raise ValueError(
                "animation reference timestamps must span [0, source_duration]"
            )
        source_indexes = [names.index(name) for name in JOINT_NAMES]
        reference_q = q_source[:, source_indexes]
        standing_q_array = np.asarray(meta["standing_q"], dtype=np.float64)
        limits = np.asarray(meta["joint_limits"], dtype=np.float64)
        if (
            standing_q_array.shape != (ACTION_DIM,)
            or not np.all(np.isfinite(standing_q_array))
            or limits.shape != (ACTION_DIM, 2)
            or not np.all(np.isfinite(limits))
            or not np.all(limits[:, 0] < limits[:, 1])
        ):
            raise ValueError(
                "animation metadata has invalid standing_q or joint_limits"
            )
        standing_q = torch.tensor(standing_q_array, dtype=torch.float32, device=device)
        scale = float(meta["action_scale"])
        policy = torch.jit.load(str(model_path), map_location=device)
        policy.eval()
        result = cls(
            root,
            device,
            policy,
            timestamps,
            reference_q,
            standing_q,
            torch.tensor(limits[:, 0], dtype=torch.float32, device=device),
            torch.tensor(limits[:, 1], dtype=torch.float32, device=device),
            scale,
            torch.zeros(ACTION_DIM, dtype=torch.float32, device=device),
            validated.action_name,
            validated.playback_mode,
            validated.timing,
        )
        return result

    def reset(self) -> None:
        """The exported v1 actor has no history; retained as an explicit boundary."""
        self.previous_action.zero_()

    def infer(self, low_state, elapsed_s: float) -> torch.Tensor:
        if not math.isfinite(elapsed_s):
            raise ValueError("animation elapsed time must be finite")
        sample = self.timing.sample(elapsed_s)
        phase, source_time = sample.phase, sample.source_time
        ref = torch.tensor(
            np.array(
                [
                    np.interp(source_time, self.timestamps, self.reference_q[:, i])
                    for i in range(ACTION_DIM)
                ]
            ),
            dtype=torch.float32,
            device=self.device,
        )
        if not sample.active:
            ref = self.standing_q.clone()
        gyro = torch.tensor(
            list(low_state.imu_state.gyroscope[:3]),
            dtype=torch.float32,
            device=self.device,
        )
        quat = torch.tensor(
            list(low_state.imu_state.quaternion[:4]),
            dtype=torch.float32,
            device=self.device,
        )
        q = torch.tensor(
            [low_state.motor_state[i].q for i in GO2_JOINT_IDS_MAP],
            dtype=torch.float32,
            device=self.device,
        )
        dq = torch.tensor(
            [low_state.motor_state[i].dq for i in GO2_JOINT_IDS_MAP],
            dtype=torch.float32,
            device=self.device,
        )
        pieces = (
            gyro,
            projected_gravity_from_imu(quat),
            q - ref,
            dq * 0.05,
            self.previous_action,
            torch.tensor(
                (math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)),
                device=self.device,
            ),
            ref - self.standing_q,
        )
        obs = torch.cat(pieces).unsqueeze(0)
        if obs.shape != (1, 56) or not torch.isfinite(obs).all():
            raise ValueError("animation LowState produced invalid observation")
        raw = self.policy(obs)
        if (
            not isinstance(raw, torch.Tensor)
            or raw.shape != (1, ACTION_DIM)
            or not torch.isfinite(raw).all()
        ):
            raise ValueError("animation policy produced invalid action")
        target = ref + self.action_scale * raw[0].clamp(-1.0, 1.0)
        self.previous_action.copy_(raw[0].clamp(-1.0, 1.0))
        target = torch.maximum(
            torch.minimum(target, self.upper_limits), self.lower_limits
        )
        if not torch.isfinite(target).all():
            raise ValueError("animation policy produced invalid joint targets")
        return target
