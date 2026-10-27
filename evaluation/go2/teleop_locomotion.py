#!/usr/bin/env python3
"""Keyboard teleoperation for a trained Go2 velocity-and-posture policy.

The keyboard changes the policy command, not raw joint torques. This keeps the
human in the same command space the policy learned:
[vx, vy, yaw_rate, pitch, roll, base_height_offset].

Requires a local desktop/OpenGL session for interactive viewer mode. Use
--headless-steps for a non-interactive load-and-step smoke test.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from queue import SimpleQueue
from typing import Final

import torch

from go2_rl_skills_v1.tasks.go2.locomotion_trot import TROT_V1_TASK_ID
from go2_rl_skills_v1.tasks.go2.locomotion_terms import VelocityPostureCommand
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.native.keys import (
    KEY_A,
    KEY_D,
    KEY_E,
    KEY_H,
    KEY_I,
    KEY_J,
    KEY_K,
    KEY_L,
    KEY_O,
    KEY_Q,
    KEY_S,
    KEY_W,
    KEY_X,
    KEY_Z,
)

COMMAND_NAMES: Final = ("vx", "vy", "yaw", "pitch", "roll", "height")
COMMAND_LIMITS: Final = torch.tensor(
    [
        [-0.75, 1.25],
        [-0.40, 0.40],
        [-0.75, 0.75],
        [-0.30, 0.30],
        [-0.20, 0.20],
        [-0.06, 0.06],
    ],
    dtype=torch.float32,
)
COMMAND_STEPS: Final = torch.tensor(
    [0.10, 0.05, 0.10, 0.04, 0.04, 0.01], dtype=torch.float32
)

# Key-to-(dimension, signed increment). Native viewer controls remain available:
# Enter reset, Space pause, Right-arrow single step, -/= playback speed.
KEY_DELTAS: Final = {
    KEY_W: (0, +1),
    KEY_S: (0, -1),
    KEY_A: (1, +1),
    KEY_D: (1, -1),
    KEY_Q: (2, +1),
    KEY_E: (2, -1),
    KEY_I: (3, +1),
    KEY_K: (3, -1),
    KEY_J: (4, +1),
    KEY_L: (4, -1),
    KEY_O: (5, +1),
    KEY_H: (5, -1),
}


class CommandedPolicy:
    """Thread-safe command layer around an RSL-RL inference policy."""

    def __init__(self, policy, command_term: VelocityPostureCommand, device: str):
        self._policy = policy
        self._term = command_term
        self._keys: SimpleQueue[int] = SimpleQueue()
        self._command = torch.zeros(6, dtype=torch.float32, device=device)
        self._limits = COMMAND_LIMITS.to(device)
        self._steps = COMMAND_STEPS.to(device)

    def enqueue_key(self, key: int) -> None:
        """Called by the MuJoCo viewer thread; do not mutate tensors here."""
        self._keys.put(key)

    def set_command(self, command: torch.Tensor) -> None:
        self._command.copy_(command.to(device=self._command.device, dtype=torch.float32))
        self._clip()

    def _clip(self) -> None:
        self._command.copy_(torch.maximum(torch.minimum(self._command, self._limits[:, 1]), self._limits[:, 0]))

    def _drain_keys(self) -> None:
        changed = False
        while not self._keys.empty():
            key = self._keys.get()
            if key == KEY_Z:
                self._command.zero_()
                changed = True
            elif key == KEY_X:
                self._command[:3].zero_()
                changed = True
            elif key in KEY_DELTAS:
                dim, direction = KEY_DELTAS[key]
                self._command[dim] += direction * self._steps[dim]
                changed = True
        if changed:
            self._clip()
            printable = ", ".join(f"{name}={value:+.2f}" for name, value in zip(COMMAND_NAMES, self._command.tolist()))
            print(f"[teleop] {printable}")

    def __call__(self, observations):
        self._drain_keys()
        # This term resamples its command internally. Overwrite it at every policy
        # step so keyboard control is authoritative between viewer frames as well.
        self._term.command_buffer[:, :] = self._command
        self._term.is_standing_env[:] = False
        return self._policy(observations)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="RSL-RL .pt checkpoint")
    parser.add_argument(
        "--initial-command",
        type=float,
        nargs=6,
        metavar=("VX", "VY", "YAW", "PITCH", "ROLL", "HEIGHT"),
        default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=0,
        help="Run this many policy steps without a window, then exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if args.headless_steps < 0:
        raise ValueError("--headless-steps must be non-negative")

    configure_torch_backends()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env_cfg = load_env_cfg(TROT_V1_TASK_ID, play=True)
    env_cfg.scene.num_envs = 1
    agent_cfg = load_rl_cfg(TROT_V1_TASK_ID)
    render_mode = None
    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(TROT_V1_TASK_ID) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    command_term = env.unwrapped.command_manager.get_term("twist")
    if not isinstance(command_term, VelocityPostureCommand):
        raise TypeError(f"Expected VelocityPostureCommand, got {type(command_term)!r}")

    policy = CommandedPolicy(runner.get_inference_policy(device=device), command_term, device)
    policy.set_command(torch.tensor(args.initial_command, dtype=torch.float32))

    print("Keyboard command map: W/S vx, A/D vy, Q/E yaw, I/K pitch, J/L roll, O/H height, X stop velocity, Z zero all.")
    if args.headless_steps:
        with torch.no_grad():
            for _ in range(args.headless_steps):
                env.step(policy(env.get_observations()))
        print(f"[teleop] headless policy smoke passed: {args.headless_steps} steps on {device}")
    else:
        viewer = NativeMujocoViewer(env, policy, frame_rate=60.0, key_callback=policy.enqueue_key)
        viewer.run()
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
