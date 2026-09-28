"""Headless source JSON and dense NumPy export for motion clips."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .motion import (
    CANONICAL_FOOT_NAMES,
    CANONICAL_JOINT_NAMES,
    Clip,
    DenseTrajectory,
    GroundPlane,
    Keyframe,
    Pose,
    validate_clip,
)


def _required(mapping: dict[str, Any], name: str) -> Any:
    if name not in mapping:
        raise ValueError(f"missing required field {name!r}")
    return mapping[name]


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _array_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON list")
    return value


def _decode_clip(payload: Any) -> Clip:
    root = _object(payload, "clip")
    version = _required(root, "format_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("format_version must be an integer")
    if version != 1:
        raise ValueError("unsupported format_version; only version 1 is supported")
    plane = _object(_required(root, "ground_plane"), "ground_plane")
    plane_normal = _array_list(_required(plane, "normal"), "ground_plane.normal")
    keys_payload = _required(root, "keyframes")
    if not isinstance(keys_payload, list):
        raise ValueError("keyframes must be a JSON list")
    keyframes: list[Keyframe] = []
    for index, item in enumerate(keys_payload):
        item = _object(item, f"keyframes[{index}]")
        pose_data = _object(_required(item, "pose"), f"keyframes[{index}].pose")
        pose = Pose(
            _array_list(_required(pose_data, "base_position"), f"keyframes[{index}].pose.base_position"),
            _array_list(_required(pose_data, "base_quaternion_wxyz"), f"keyframes[{index}].pose.base_quaternion_wxyz"),
            _array_list(_required(pose_data, "joint_positions"), f"keyframes[{index}].pose.joint_positions"),
        )
        grounded = _array_list(_required(item, "grounded"), f"keyframes[{index}].grounded")
        pin_targets = item.get("pin_targets", {})
        if not isinstance(pin_targets, dict):
            raise ValueError(f"keyframes[{index}].pin_targets must be an object")
        keyframes.append(Keyframe(
            id=_required(item, "id"), time=_required(item, "time"), pose=pose,
            grounded=grounded, transition=_required(item, "transition"), pin_targets=pin_targets,
        ))
    return Clip(
        format_version=version,
        robot_id=_required(root, "robot_id"),
        joint_names=tuple(_array_list(_required(root, "joint_names"), "joint_names")),
        foot_names=tuple(_array_list(_required(root, "foot_names"), "foot_names")),
        ground_plane=GroundPlane(plane_normal, _required(plane, "offset")),
        sample_rate_hz=_required(root, "sample_rate_hz"), keyframes=tuple(keyframes),
    )


def _robot_limits(robot: Any) -> Any:
    try:
        return robot.joint_limits
    except AttributeError as exc:
        raise ValueError("robot must expose joint_limits") from exc


def load_clip(path: str | Path, robot: Any) -> Clip:
    """Load and validate an editable version-1 JSON clip."""
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"could not read clip {path!s}: {exc}") from exc
    clip = _decode_clip(payload)
    if tuple(getattr(robot, "joint_names", ())) != CANONICAL_JOINT_NAMES or tuple(getattr(robot, "foot_names", ())) != CANONICAL_FOOT_NAMES:
        raise ValueError("robot names do not match canonical Go2 names")
    validate_clip(clip, _robot_limits(robot))
    return clip


def _clip_dict(clip: Clip) -> dict[str, Any]:
    return {
        "format_version": int(clip.format_version), "robot_id": clip.robot_id,
        "joint_names": list(clip.joint_names), "foot_names": list(clip.foot_names),
        "ground_plane": {"normal": np.asarray(clip.ground_plane.normal).tolist(), "offset": float(clip.ground_plane.offset)},
        "sample_rate_hz": float(clip.sample_rate_hz),
        "keyframes": [{
            "id": key.id, "time": float(key.time),
            "pose": {"base_position": np.asarray(key.pose.base_position).tolist(),
                     "base_quaternion_wxyz": np.asarray(key.pose.base_quaternion_wxyz).tolist(),
                     "joint_positions": np.asarray(key.pose.joint_positions).tolist()},
            "grounded": np.asarray(key.grounded).tolist(), "transition": key.transition,
            "pin_targets": {name: np.asarray(target, dtype=float).tolist() for name, target in key.pin_targets.items()},
        } for key in clip.keyframes],
    }


def save_clip(clip: Clip, path: str | Path, robot: Any) -> None:
    """Validate and write the authoritative editable source JSON."""
    if tuple(getattr(robot, "joint_names", ())) != CANONICAL_JOINT_NAMES or tuple(getattr(robot, "foot_names", ())) != CANONICAL_FOOT_NAMES:
        raise ValueError("robot names do not match canonical Go2 names")
    validate_clip(clip, _robot_limits(robot))
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(_clip_dict(clip), stream, indent=2, allow_nan=False)
        stream.write("\n")


def _dense_arrays(trajectory: DenseTrajectory) -> dict[str, np.ndarray]:
    timestamps = np.asarray(trajectory.timestamps)
    if timestamps.ndim != 1:
        raise ValueError(f"timestamps has invalid shape {timestamps.shape}; expected (N,)")
    count = len(timestamps)
    pinned = np.zeros((count, 4), dtype=bool) if trajectory.pinned is None else np.asarray(trajectory.pinned)
    pin_errors = np.zeros((count, 4), dtype=float) if trajectory.pin_position_errors is None else np.asarray(trajectory.pin_position_errors)
    arrays = {
        "timestamps": timestamps,
        "joint_positions": np.asarray(trajectory.joint_positions),
        "base_positions": np.asarray(trajectory.base_positions),
        "base_quaternions_wxyz": np.asarray(trajectory.base_quaternions_wxyz),
        "grounded": np.asarray(trajectory.grounded),
        "foot_height_errors": np.asarray(trajectory.foot_height_errors),
        "contact_satisfied": np.asarray(trajectory.contact_satisfied),
        "solver_success": np.asarray(trajectory.solver_success),
        "pinned": pinned,
        "pin_position_errors": pin_errors,
    }
    expected = {"timestamps": (None,), "joint_positions": (None, 12), "base_positions": (None, 3), "base_quaternions_wxyz": (None, 4), "grounded": (None, 4), "foot_height_errors": (None, 4), "contact_satisfied": (None, 4), "solver_success": (None,), "pinned": (None, 4), "pin_position_errors": (None, 4)}
    n: int | None = None
    for name, array in arrays.items():
        shape = expected[name]
        if len(shape) != array.ndim or any(dim is not None and array.shape[i] != dim for i, dim in enumerate(shape)):
            raise ValueError(f"{name} has invalid shape {array.shape}; expected {shape}")
        if n is None: n = array.shape[0]
        if array.shape[0] != n or n == 0: raise ValueError("dense arrays must be nonempty and share their first dimension")
        if name in ("grounded", "contact_satisfied", "solver_success", "pinned"):
            if array.dtype.kind != "b": raise ValueError(f"{name} must contain actual booleans")
        elif array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain finite numeric values")
    if np.any(arrays["pin_position_errors"] < 0):
        raise ValueError("pin_position_errors must be nonnegative")
    if np.any(~arrays["pinned"] & (arrays["pin_position_errors"] != 0)):
        raise ValueError("pin_position_errors must be zero for unpinned feet")
    norms = np.linalg.norm(np.asarray(trajectory.base_quaternions_wxyz, dtype=float), axis=1)
    if not np.all(np.isclose(norms, 1.0, rtol=0.0, atol=1e-6)):
        raise ValueError("base quaternions must be normalized WXYZ")
    timestamps = np.asarray(trajectory.timestamps, dtype=float)
    if timestamps[0] != 0 or np.any(np.diff(timestamps) <= 0): raise ValueError("timestamps must start at zero and be strictly ascending")
    return arrays


def export_npz(trajectory: DenseTrajectory, path: str | Path) -> None:
    """Write a validated dense trajectory without generation or solving."""
    if not isinstance(trajectory, DenseTrajectory): raise ValueError("trajectory must be a DenseTrajectory")
    if isinstance(trajectory.format_version, bool) or not isinstance(trajectory.format_version, (int, np.integer)) or trajectory.format_version != 1 or trajectory.robot_id != "go2": raise ValueError("unsupported dense format metadata")
    if tuple(trajectory.joint_names) != CANONICAL_JOINT_NAMES or tuple(trajectory.foot_names) != CANONICAL_FOOT_NAMES: raise ValueError("dense metadata names do not match canonical order")
    if not isinstance(trajectory.ground_plane, GroundPlane): raise ValueError("ground_plane must be a GroundPlane")
    plane = trajectory.ground_plane
    try:
        normal = np.asarray(plane.normal, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("ground plane normal must be finite unit vector") from exc
    if normal.shape != (3,) or not np.all(np.isfinite(normal)) or not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-6, rtol=0): raise ValueError("ground plane normal must be finite unit vector")
    if not isinstance(plane.offset, (int, float, np.integer, np.floating)) or not np.isfinite(plane.offset): raise ValueError("ground plane offset must be finite")
    arrays = _dense_arrays(trajectory)
    from go2_description import JOINT_LIMITS
    limits = np.asarray(JOINT_LIMITS, dtype=float)
    joints = np.asarray(trajectory.joint_positions)
    if np.any(joints < limits[:, 0]) or np.any(joints > limits[:, 1]):
        raise ValueError("joint_positions must lie within canonical Go2 joint limits")
    np.savez(path, format_version=np.asarray(1, dtype=np.int64), robot_id=np.asarray("go2"), joint_names=np.asarray(CANONICAL_JOINT_NAMES), foot_names=np.asarray(CANONICAL_FOOT_NAMES), ground_plane_normal=normal, ground_plane_offset=np.asarray(plane.offset), **arrays)
