"""Plain sparse-motion records, validation, and reference interpolation.

This module deliberately has no robot-model, solver, UI, or serialization
imports.  Consumers must call :func:`validate_clip` with limits supplied by
the robot adapter before trusting editable data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


from go2_description import FOOT_NAMES as CANONICAL_FOOT_NAMES, JOINT_NAMES as CANONICAL_JOINT_NAMES
FORMAT_VERSION = 1
ROBOT_ID = "go2"
Transition = Literal["linear", "smoothstep"]


@dataclass(frozen=True)
class Pose:
    """Floating-base pose in metres/radians using a world-from-base WXYZ quaternion."""

    base_position: ArrayLike
    base_quaternion_wxyz: ArrayLike
    joint_positions: ArrayLike


@dataclass(frozen=True)
class GroundPlane:
    """A unit-normal plane defined by ``normal dot point + offset = 0``."""

    normal: ArrayLike
    offset: float


@dataclass(frozen=True)
class Keyframe:
    """A whole-pose key and its outgoing transition/contact intent."""

    id: str
    time: float
    pose: Pose
    grounded: ArrayLike
    transition: Transition = "smoothstep"
    pin_targets: dict[str, ArrayLike] = field(default_factory=dict)


@dataclass(frozen=True)
class Clip:
    """Authoritative editable sparse motion source."""

    format_version: int
    robot_id: str
    joint_names: tuple[str, ...]
    foot_names: tuple[str, ...]
    ground_plane: GroundPlane
    sample_rate_hz: float
    keyframes: tuple[Keyframe, ...]


@dataclass(frozen=True)
class DenseTrajectory:
    """Generated samples and per-sample contact diagnostics.

    ``grounded`` is intended contact, while ``contact_satisfied`` reports the
    achieved height result.  This is an ordinary data record; T3 validates it
    before writing an NPZ file.
    """

    timestamps: ArrayLike
    joint_positions: ArrayLike
    base_positions: ArrayLike
    base_quaternions_wxyz: ArrayLike
    grounded: ArrayLike
    foot_height_errors: ArrayLike
    contact_satisfied: ArrayLike
    solver_success: ArrayLike
    ground_plane: GroundPlane
    format_version: int = FORMAT_VERSION
    robot_id: str = ROBOT_ID
    joint_names: tuple[str, ...] = CANONICAL_JOINT_NAMES
    foot_names: tuple[str, ...] = CANONICAL_FOOT_NAMES
    pinned: ArrayLike | None = None
    pin_position_errors: ArrayLike | None = None

    def pose_at(self, index: int) -> Pose:
        """Return the achieved pose at a sample index."""
        return Pose(
            np.asarray(self.base_positions)[index].copy(),
            np.asarray(self.base_quaternions_wxyz)[index].copy(),
            np.asarray(self.joint_positions)[index].copy(),
        )


def _array(value: ArrayLike, shape: tuple[int, ...], name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _joint_limits(joint_limits: ArrayLike) -> NDArray[np.float64]:
    limits = _array(joint_limits, (12, 2), "joint_limits")
    if np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError("joint_limits lower bounds must not exceed upper bounds")
    return limits


def validate_pose(pose: Pose, joint_limits: ArrayLike) -> None:
    """Validate a pose against explicit adapter-provided limits.

    Quaternions must already be normalized to within ``1e-6``; validation does
    not repair input data because source files should preserve their meaning.
    """
    if not isinstance(pose, Pose):
        raise ValueError("pose must be a Pose")
    _array(pose.base_position, (3,), "pose.base_position")
    quaternion = _array(pose.base_quaternion_wxyz, (4,), "pose.base_quaternion_wxyz")
    norm = float(np.linalg.norm(quaternion))
    if norm == 0.0 or not np.isclose(norm, 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("pose.base_quaternion_wxyz must be normalized (WXYZ)")
    joints = _array(pose.joint_positions, (12,), "pose.joint_positions")
    limits = _joint_limits(joint_limits)
    if np.any(joints < limits[:, 0]) or np.any(joints > limits[:, 1]):
        raise ValueError("pose.joint_positions must lie within joint_limits")


def _validate_ground_plane(ground_plane: GroundPlane) -> None:
    if not isinstance(ground_plane, GroundPlane):
        raise ValueError("ground_plane must be a GroundPlane")
    normal = _array(ground_plane.normal, (3,), "ground_plane.normal")
    if not isinstance(ground_plane.offset, (int, float, np.integer, np.floating)) or not np.isfinite(ground_plane.offset):
        raise ValueError("ground_plane.offset must be a finite number")
    if not np.isclose(np.linalg.norm(normal), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("ground_plane.normal must be unit length")


def validate_pin_targets(pin_targets: Mapping[str, ArrayLike]) -> None:
    """Validate authored foot-position anchors without changing their values."""
    if not isinstance(pin_targets, dict):
        raise ValueError("keyframe.pin_targets must be a dictionary")
    for name, target in pin_targets.items():
        if name not in CANONICAL_FOOT_NAMES:
            raise ValueError(f"keyframe.pin_targets has unknown foot {name!r}")
        raw = np.asarray(target)
        if raw.shape != (3,) or raw.dtype.kind not in "iuf":
            raise ValueError(f"keyframe.pin_targets[{name!r}] must be a finite real XYZ vector")
        target_array = np.asarray(raw, dtype=float)
        if not np.all(np.isfinite(target_array)):
            raise ValueError(f"keyframe.pin_targets[{name!r}] must be a finite real XYZ vector")


def validate_clip(clip: Clip, joint_limits: ArrayLike) -> None:
    """Validate the editable format, including ordering and explicit bounds."""
    if not isinstance(clip, Clip):
        raise ValueError("clip must be a Clip")
    if isinstance(clip.format_version, bool) or not isinstance(clip.format_version, (int, np.integer)) or clip.format_version != FORMAT_VERSION:
        raise ValueError(f"format_version must be supported version {FORMAT_VERSION}")
    if clip.robot_id != ROBOT_ID:
        raise ValueError(f"robot_id must be {ROBOT_ID!r}")
    if tuple(clip.joint_names) != CANONICAL_JOINT_NAMES:
        raise ValueError("joint_names must use the explicit canonical Go2 order")
    if tuple(clip.foot_names) != CANONICAL_FOOT_NAMES:
        raise ValueError("foot_names must be ('FL', 'FR', 'RL', 'RR')")
    if not isinstance(clip.sample_rate_hz, (int, float, np.integer, np.floating)) or not np.isfinite(clip.sample_rate_hz) or clip.sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be a positive finite number")
    _validate_ground_plane(clip.ground_plane)
    if not isinstance(clip.keyframes, tuple) or not clip.keyframes:
        raise ValueError("keyframes must be a non-empty tuple")

    limits = _joint_limits(joint_limits)
    ids: set[str] = set()
    previous_time: float | None = None
    for index, keyframe in enumerate(clip.keyframes):
        if not isinstance(keyframe, Keyframe):
            raise ValueError(f"keyframes[{index}] must be a Keyframe")
        if not isinstance(keyframe.id, str) or not keyframe.id or keyframe.id in ids:
            raise ValueError("keyframe IDs must be non-empty unique strings")
        ids.add(keyframe.id)
        if not isinstance(keyframe.time, (int, float, np.integer, np.floating)) or not np.isfinite(keyframe.time):
            raise ValueError("keyframe times must be finite numbers")
        if keyframe.time < 0 or (previous_time is not None and keyframe.time <= previous_time):
            raise ValueError("keyframe times must be nonnegative, unique, and strictly ascending")
        if index == 0 and keyframe.time != 0:
            raise ValueError("the first keyframe time must be exactly zero")
        previous_time = float(keyframe.time)
        validate_pose(keyframe.pose, limits)
        grounded = np.asarray(keyframe.grounded)
        if grounded.shape != (4,) or not all(isinstance(value, (bool, np.bool_)) for value in grounded):
            raise ValueError("keyframe.grounded must contain exactly four booleans")
        if keyframe.transition not in ("linear", "smoothstep"):
            raise ValueError("keyframe.transition must be 'linear' or 'smoothstep'")
        validate_pin_targets(keyframe.pin_targets)


def _normalized_quaternion(value: ArrayLike, name: str) -> NDArray[np.float64]:
    quaternion = _array(value, (4,), name)
    norm = float(np.linalg.norm(quaternion))
    if norm == 0.0:
        raise ValueError(f"{name} must have nonzero norm")
    return quaternion / norm


def _slerp_wxyz(start: ArrayLike, end: ArrayLike, progress: float) -> NDArray[np.float64]:
    first = _normalized_quaternion(start, "start.base_quaternion_wxyz")
    second = _normalized_quaternion(end, "end.base_quaternion_wxyz")
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return (first + progress * (second - first)) / np.linalg.norm(first + progress * (second - first))
    theta = float(np.arccos(dot))
    sin_theta = float(np.sin(theta))
    return (np.sin((1.0 - progress) * theta) / sin_theta) * first + (np.sin(progress * theta) / sin_theta) * second


def interpolate_pose(start: Pose, end: Pose, progress: float) -> Pose:
    """Interpolate a pose with shared scalar progress and shortest-arc SLERP."""
    if not isinstance(progress, (int, float, np.integer, np.floating)) or not np.isfinite(progress) or not 0.0 <= progress <= 1.0:
        raise ValueError("progress must be a finite value in [0, 1]")
    progress = float(progress)
    return Pose(
        (1.0 - progress) * _array(start.base_position, (3,), "start.base_position") + progress * _array(end.base_position, (3,), "end.base_position"),
        _slerp_wxyz(start.base_quaternion_wxyz, end.base_quaternion_wxyz, progress),
        (1.0 - progress) * _array(start.joint_positions, (12,), "start.joint_positions") + progress * _array(end.joint_positions, (12,), "end.joint_positions"),
    )


def interpolate_keyframes(start: Keyframe, end: Keyframe, timestamp: float) -> Pose:
    """Evaluate the segment from ``start`` to ``end`` at an inclusive timestamp."""
    if not isinstance(timestamp, (int, float, np.integer, np.floating)) or not np.isfinite(timestamp):
        raise ValueError("timestamp must be finite")
    if end.time <= start.time:
        raise ValueError("keyframes must have increasing times")
    if timestamp < start.time or timestamp > end.time:
        raise ValueError("timestamp must lie within the keyframe segment")
    progress = (float(timestamp) - float(start.time)) / (float(end.time) - float(start.time))
    if start.transition == "smoothstep":
        progress = 3.0 * progress**2 - 2.0 * progress**3
    elif start.transition != "linear":
        raise ValueError("keyframe.transition must be 'linear' or 'smoothstep'")
    return interpolate_pose(start.pose, end.pose, progress)


def sample_timestamps(clip: Clip) -> NDArray[np.float64]:
    """Return the regular sample grid plus each authored key time exactly.

    Grid timestamps that round to an authored timestamp are replaced with the
    authored float.  Distinct authored times are never coalesced merely because
    they are numerically close.
    """
    if not isinstance(clip, Clip) or not isinstance(clip.keyframes, tuple) or not clip.keyframes:
        raise ValueError("clip must contain keyframes")
    if not isinstance(clip.sample_rate_hz, (int, float, np.integer, np.floating)) or not np.isfinite(clip.sample_rate_hz) or clip.sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be a positive finite number")
    key_times = [float(key.time) for key in clip.keyframes]
    if any(not np.isfinite(time) for time in key_times) or key_times[0] != 0 or any(later <= earlier for earlier, later in zip(key_times, key_times[1:])):
        raise ValueError("keyframe times must start at zero and be strictly ascending")
    final_time = key_times[-1]
    if len(key_times) == 1:
        return np.asarray([key_times[0]], dtype=float)
    step = 1.0 / float(clip.sample_rate_hz)
    count = int(np.floor(final_time / step))
    regular = [index * step for index in range(count + 1)]
    if regular[-1] < final_time:
        regular.append(final_time)
    # Key times take precedence only over a regular grid value effectively
    # representing the same mathematical point; keys themselves stay distinct.
    # Remove only grid values near a key, then append all authored values.  In
    # particular, this preserves two nearby authored timestamps independently.
    regular = [
        timestamp
        for timestamp in regular
        if not any(np.isclose(timestamp, key_time, rtol=0.0, atol=1e-12) for key_time in key_times)
    ]
    return np.asarray(sorted(set(regular).union(key_times)), dtype=float)
