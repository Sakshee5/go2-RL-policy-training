from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch

COMMAND_DIM = 6
ACTION_DIM = 12
OBS_DIM = 50
LOWCMD_MOTOR_DIM = 20
PHASE_PERIOD_S = 0.6
LOCOMOTION_COMMAND_LIMITS = (
    (-0.75, 1.25),
    (-0.40, 0.40),
    (-0.75, 0.75),
    (-0.30, 0.30),
    (-0.20, 0.20),
    (-0.06, 0.06),
)
COMMAND_NAMES = ("vx", "vy", "yaw", "pitch", "roll", "height")
COMMAND_STEPS = (0.10, 0.05, 0.10, 0.04, 0.04, 0.01)

# Policy joint order -> Unitree motor index.
from go2_description import MOTOR_INDICES as GO2_JOINT_IDS_MAP
GO2_STIFFNESS = (20.0, 20.0, 40.0, 20.0, 20.0, 40.0, 20.0, 20.0, 40.0, 20.0, 20.0, 40.0)
GO2_DAMPING = (1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0)

# Fallback training defaults if the TorchScript sidecar meta is missing.
DEFAULT_JOINT_POS = (
    -0.1,
    0.9,
    -1.8,
    0.1,
    0.9,
    -1.8,
    -0.1,
    0.9,
    -1.8,
    0.1,
    0.9,
    -1.8,
)
DEFAULT_ACTION_SCALE = 0.25


@dataclass(frozen=True)
class LoadedLocomotionPolicy:
    checkpoint: Path
    device: str
    default_joint_pos: torch.Tensor
    action_scale: torch.Tensor
    command_limits: torch.Tensor
    policy: torch.jit.ScriptModule

    def close(self) -> None:
        return


def resolve_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _meta_path_for(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(checkpoint.suffix + ".meta.json")


def _load_meta(checkpoint: Path) -> dict:
    meta_path = _meta_path_for(checkpoint)
    if not meta_path.is_file():
        return {
            "default_joint_pos": list(DEFAULT_JOINT_POS),
            "action_scale": DEFAULT_ACTION_SCALE,
        }
    return json.loads(meta_path.read_text())


def load_locomotion_policy(checkpoint: Path, device: str | None = None) -> LoadedLocomotionPolicy:
    """Load a TorchScript trot actor exported by training/recipes/go2/export_trot_torchscript.py."""

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    selected_device = device or resolve_device()
    meta = _load_meta(checkpoint)
    policy = torch.jit.load(str(checkpoint), map_location=selected_device)
    policy.eval()

    default_joint_pos = torch.tensor(
        meta.get("default_joint_pos", DEFAULT_JOINT_POS),
        dtype=torch.float32,
        device=selected_device,
    )
    if default_joint_pos.numel() != ACTION_DIM:
        raise ValueError(
            f"default_joint_pos must have {ACTION_DIM} values, got {default_joint_pos.numel()}"
        )

    scale_value = float(meta.get("action_scale", DEFAULT_ACTION_SCALE))
    action_scale = torch.full(
        (ACTION_DIM,),
        scale_value,
        dtype=torch.float32,
        device=selected_device,
    )

    return LoadedLocomotionPolicy(
        checkpoint=checkpoint,
        device=selected_device,
        default_joint_pos=default_joint_pos,
        action_scale=action_scale,
        command_limits=torch.tensor(
            LOCOMOTION_COMMAND_LIMITS, dtype=torch.float32, device=selected_device
        ),
        policy=policy,
    )


def clamp_command(command: torch.Tensor, command_limits: torch.Tensor) -> torch.Tensor:
    return torch.maximum(
        torch.minimum(command, command_limits[:, 1]),
        command_limits[:, 0],
    )


def extract_action_tensor(action) -> torch.Tensor:
    if isinstance(action, torch.Tensor):
        return action
    if isinstance(action, dict) and "actions" in action:
        return action["actions"]
    raise TypeError(f"Unsupported action type: {type(action)!r}")


def process_raw_action(
    raw_action: torch.Tensor,
    *,
    action_scale: torch.Tensor,
    default_joint_pos: torch.Tensor,
) -> torch.Tensor:
    return raw_action * action_scale.unsqueeze(0) + default_joint_pos.unsqueeze(0)


def _quat_rotate_inverse(quat_wxyz: torch.Tensor, vec_xyz: torch.Tensor) -> torch.Tensor:
    qw = quat_wxyz[0]
    qx, qy, qz = quat_wxyz[1:]
    q_vec = torch.stack((qx, qy, qz))
    uv = torch.cross(q_vec, vec_xyz, dim=0)
    uuv = torch.cross(q_vec, uv, dim=0)
    return vec_xyz - 2.0 * qw * uv + 2.0 * uuv


def projected_gravity_from_imu(quat_wxyz: torch.Tensor) -> torch.Tensor:
    gravity_w = torch.tensor((0.0, 0.0, -1.0), dtype=torch.float32, device=quat_wxyz.device)
    return _quat_rotate_inverse(quat_wxyz, gravity_w)


class LocomotionObservationBuilder:
    """Build the locomotion-policy actor observation from Unitree low-level state."""

    def __init__(
        self,
        *,
        default_joint_pos: torch.Tensor,
        device: str,
        phase_period_s: float = PHASE_PERIOD_S,
    ) -> None:
        self.default_joint_pos = default_joint_pos.to(device=device, dtype=torch.float32)
        self.device = device
        self.phase_period_s = phase_period_s
        self.last_action = torch.zeros(ACTION_DIM, dtype=torch.float32, device=device)
        self.start_time = time.perf_counter()

    def build_frame(self, low_state, command: torch.Tensor) -> torch.Tensor:
        command = command.to(device=self.device, dtype=torch.float32)
        gyro = torch.tensor(
            list(low_state.imu_state.gyroscope[:3]),
            dtype=torch.float32,
            device=self.device,
        )
        quat_wxyz = torch.tensor(
            list(low_state.imu_state.quaternion[:4]),
            dtype=torch.float32,
            device=self.device,
        )
        projected_gravity = projected_gravity_from_imu(quat_wxyz)

        joint_pos = torch.tensor(
            [low_state.motor_state[i].q for i in GO2_JOINT_IDS_MAP],
            dtype=torch.float32,
            device=self.device,
        )
        joint_vel = torch.tensor(
            [low_state.motor_state[i].dq for i in GO2_JOINT_IDS_MAP],
            dtype=torch.float32,
            device=self.device,
        )
        joint_pos_rel = joint_pos - self.default_joint_pos

        elapsed_s = time.perf_counter() - self.start_time
        if torch.linalg.norm(command[:3]).item() < 0.1:
            phase = torch.zeros(2, dtype=torch.float32, device=self.device)
        else:
            phase_angle = (elapsed_s % self.phase_period_s) / self.phase_period_s * 2.0 * math.pi
            phase = torch.tensor(
                (math.sin(phase_angle), math.cos(phase_angle)),
                dtype=torch.float32,
                device=self.device,
            )

        return torch.cat(
            (
                gyro,
                projected_gravity,
                command,
                phase,
                joint_pos_rel,
                joint_vel,
                self.last_action,
            )
        )

    def build(self, low_state, command: torch.Tensor) -> torch.Tensor:
        return self.build_frame(low_state, command).unsqueeze(0)

    def update_last_action(self, action: torch.Tensor) -> None:
        self.last_action.copy_(action.reshape(-1).to(device=self.device, dtype=torch.float32))

    def reset(self) -> None:
        """Drop action/phase state before re-entering walking inference."""
        self.last_action.zero_()
        self.start_time = time.perf_counter()
