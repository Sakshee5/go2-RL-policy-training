"""Timing and reset state shared by the marking training task and evaluators.

This module deliberately has no simulator dependency.  It is the single source
of truth for the fixed standing--motion--standing episode schedule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import numpy as np

from .abi import STANDING_Q
from .reference import MotionReference

POLICY_DT = 0.02
PHYSICS_DT = 0.005
ENTRY_HOLD_S = 0.50
EXIT_HOLD_S = 0.75
TIME_SCALE = 1.5
SOURCE_DURATION_S = 4.3
MOTION_DURATION_S = SOURCE_DURATION_S * TIME_SCALE
EPISODE_DURATION_S = ENTRY_HOLD_S + MOTION_DURATION_S + EXIT_HOLD_S


@dataclass(frozen=True)
class MarkingTaskCfg:
    """Public, serializable parameters for the standalone correction task."""
    policy_dt: float = POLICY_DT
    physics_dt: float = PHYSICS_DT
    entry_hold_s: float = ENTRY_HOLD_S
    exit_hold_s: float = EXIT_HOLD_S
    time_scale: float = TIME_SCALE
    source_duration: float = SOURCE_DURATION_S
    robust: bool = False
    foot_friction: tuple[float, float, float] = (0.6, 0.005, 0.0001)
    robust_foot_sliding_friction: tuple[float, float] = (0.35, 0.55)
    base_com_xy_range: float = 0.005
    base_com_z_range: float = 0.003
    encoder_bias_range: float = 0.005
    gyro_noise_range: float = 0.05
    joint_noise_range: float = 0.003
    velocity_noise_range: float = 0.10
    gravity_noise_range: float = 0.01

    @property
    def motion_duration_s(self) -> float:
        return self.source_duration * self.time_scale

    @property
    def source_duration_s(self) -> float:
        """Compatibility spelling for callers that include units in field use."""
        return self.source_duration

    @property
    def episode_duration_s(self) -> float:
        return self.entry_hold_s + self.motion_duration_s + self.exit_hold_s


@dataclass
class MarkingEpisode:
    """Reference scheduler with task-local reset state.

    ``anchor_xy`` and ``anchor_heading`` are retained for consumers that map the
    kinematic base reference into a particular simulator world.  Actor state is
    intentionally reset here as well, preventing previous corrections leaking
    across episodes.
    """
    reference: MotionReference
    cfg: MarkingTaskCfg = field(default_factory=MarkingTaskCfg)
    previous_action: np.ndarray = field(default_factory=lambda: np.zeros(12, np.float32))
    anchor_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    anchor_heading: float = 0.0

    @classmethod
    def load(cls, reference_path: str | Path, cfg: MarkingTaskCfg | None = None) -> "MarkingEpisode":
        return cls(MotionReference.load(reference_path), cfg or MarkingTaskCfg())

    def reset(self, *, anchor_xy: np.ndarray | tuple[float, float] = (0.0, 0.0), anchor_heading: float = 0.0) -> None:
        xy = np.asarray(anchor_xy, dtype=np.float32)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)) or not math.isfinite(anchor_heading):
            raise ValueError("reset anchor must be finite XY and heading")
        self.anchor_xy = xy.copy()
        self.anchor_heading = float(anchor_heading)
        self.previous_action.fill(0.0)

    def sample(self, elapsed: float) -> dict[str, np.ndarray | float | bool]:
        if not math.isfinite(elapsed):
            raise ValueError("elapsed must be finite")
        elapsed = max(0.0, float(elapsed))
        phase = float(np.clip((elapsed - self.cfg.entry_hold_s) / self.cfg.motion_duration_s, 0.0, 1.0))
        source_time = phase * self.cfg.source_duration_s
        if elapsed < self.cfg.entry_hold_s or elapsed >= self.cfg.entry_hold_s + self.cfg.motion_duration_s:
            q = STANDING_Q.copy()
            reference = {"joint_positions": q}
        else:
            reference = self.reference.sample(source_time)
            # The source clip lives in its authored world frame.  Preserve its
            # vertical coordinate while placing its first XY at the reset
            # anchor, then rotate subsequent XY displacement by reset heading.
            first = self.reference.sample(0.0)
            offset = np.asarray(reference["base_positions"], dtype=np.float32) - np.asarray(first["base_positions"], dtype=np.float32)
            c, s = math.cos(self.anchor_heading), math.sin(self.anchor_heading)
            rotated_xy = np.array((c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]), dtype=np.float32)
            position = np.asarray(reference["base_positions"], dtype=np.float32).copy()
            position[:2] = self.anchor_xy + rotated_xy
            reference["base_positions"] = position
            # WXYZ heading quaternion left-multiplies source body-to-world pose.
            w, x, y, z = np.asarray(reference["base_quaternions_wxyz"], dtype=np.float32)
            hw, hz = math.cos(self.anchor_heading / 2), math.sin(self.anchor_heading / 2)
            reference["base_quaternions_wxyz"] = np.asarray((hw*w-hz*z, hw*x-hz*y, hw*y+hz*x, hw*z+hz*w), dtype=np.float32)
        return {
            "elapsed": elapsed,
            "phase": phase,
            "source_time": source_time,
            "done": elapsed >= self.cfg.episode_duration_s,
            "reference": reference,
            "previous_action": self.previous_action.copy(),
            "anchor_xy": self.anchor_xy.copy(),
            "anchor_heading": self.anchor_heading,
        }
