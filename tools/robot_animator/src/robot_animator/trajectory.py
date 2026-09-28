"""Deterministic dense trajectory generation for sparse Go2 clips.

Generation evaluates every sample independently from its interpolated sparse
reference.  This makes results independent of playback/scrubbing history and
keeps authored exact keys easy to account for.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .ik import solve_pose
from .motion import Clip, DenseTrajectory, Pose, interpolate_keyframes, sample_timestamps, validate_clip
from .settings import Settings

if TYPE_CHECKING:
    from .robot import Go2Robot


def _settings(value: Settings | None) -> Settings:
    """Check settings even when a clip has no grounded samples to solve."""
    result = Settings() if value is None else value
    if not isinstance(result, Settings):
        raise ValueError("settings must be a Settings")
    numeric = (
        result.contact_tolerance_m,
        result.orientation_tolerance_rad,
        result.position_target_weight_per_m,
        result.orientation_target_weight_per_rad,
        result.base_position_posture_weight_per_m,
        result.base_orientation_posture_weight_per_rad,
        result.joint_posture_weight_per_rad,
    )
    if (
        not all(isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, bool) and np.isfinite(item) and item > 0 for item in numeric)
        or isinstance(result.max_nfev, bool)
        or not isinstance(result.max_nfev, (int, np.integer))
        or result.max_nfev <= 0
    ):
        raise ValueError("settings weights, tolerances, and max_nfev must be positive")
    return result


def _height_diagnostics(robot: "Go2Robot", pose: Pose, clip: Clip, grounded: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    normal = np.asarray(clip.ground_plane.normal, dtype=float)
    centers = robot.foot_centers(pose)
    errors = np.asarray(normal @ centers.T + clip.ground_plane.offset - robot.foot_radii, dtype=float)
    satisfied = np.logical_or(~grounded, np.abs(errors) <= tolerance)
    return errors, satisfied.astype(bool, copy=False)


def _reference_at(clip: Clip, timestamp: float) -> tuple[Pose, np.ndarray, dict[str, np.ndarray], bool]:
    """Return reference, contact intent, key-only pins, and exact-key status."""
    keys = clip.keyframes
    times = np.asarray([key.time for key in keys], dtype=float)
    index = int(np.searchsorted(times, timestamp, side="left"))
    if index < len(keys) and timestamp == times[index]:
        key = keys[index]
        pins = {name: np.asarray(target, dtype=float).copy() for name, target in key.pin_targets.items()}
        return key.pose, np.asarray(key.grounded, dtype=bool).copy(), pins, True
    # sample_timestamps guarantees samples are in range and exact endpoint
    # samples were handled above, so this is an open segment.
    if index == 0 or index == len(keys):
        raise ValueError("sample timestamp lies outside the clip")
    start, end = keys[index - 1], keys[index]
    grounded = np.logical_and(np.asarray(start.grounded, dtype=bool), np.asarray(end.grounded, dtype=bool))
    return interpolate_keyframes(start, end, timestamp), grounded, {}, False


def _pin_diagnostics(robot: "Go2Robot", pose: Pose, pins: dict[str, np.ndarray], tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Return zero errors for unpinned feet and target distances for anchors."""
    errors = np.zeros(4, dtype=float)
    satisfied = np.ones(4, dtype=bool)
    if pins:
        centers = robot.foot_centers(pose)
        for index, name in enumerate(("FL", "FR", "RL", "RR")):
            if name in pins:
                errors[index] = float(np.linalg.norm(centers[index] - pins[name]))
                satisfied[index] = errors[index] <= tolerance
    return errors, satisfied


def generate_trajectory(clip: Clip, robot: "Go2Robot", settings: Settings | None = None) -> DenseTrajectory:
    """Generate achieved, contact-corrected samples without changing ``clip``.

    Exact authored keys use their own contact flags.  In an open segment a foot
    is constrained only if both endpoint keys request grounding.  Every solve
    starts from the same interpolated reference used as its posture reference;
    no prior result or UI state affects later samples.
    """
    if not hasattr(robot, "joint_limits") or not hasattr(robot, "foot_centers") or not hasattr(robot, "foot_radii"):
        raise ValueError("robot must expose Go2 joint limits, foot centers, and foot radii")
    validate_clip(clip, robot.joint_limits)
    cfg = _settings(settings)
    timestamps = sample_timestamps(clip)
    count = len(timestamps)

    joints = np.empty((count, 12), dtype=float)
    positions = np.empty((count, 3), dtype=float)
    quaternions = np.empty((count, 4), dtype=float)
    grounded = np.empty((count, 4), dtype=bool)
    height_errors = np.empty((count, 4), dtype=float)
    contact_satisfied = np.empty((count, 4), dtype=bool)
    solver_success = np.empty(count, dtype=bool)
    pinned = np.empty((count, 4), dtype=bool)
    pin_position_errors = np.empty((count, 4), dtype=float)
    solved_cache: dict[tuple[object, ...], object] = {}

    for sample_index, timestamp in enumerate(timestamps):
        reference, intent, pins, exact_key = _reference_at(clip, float(timestamp))
        initial_errors, initial_contacts = _height_diagnostics(robot, reference, clip, intent, cfg.contact_tolerance_m)
        initial_pin_errors, initial_pins = _pin_diagnostics(robot, reference, pins, cfg.contact_tolerance_m)

        # Preserve a valid authored key byte-for-byte in its pose components.
        # It already meets every active generated constraint.
        if (not np.any(intent) and not pins) or (exact_key and bool(np.all(initial_contacts)) and bool(np.all(initial_pins))):
            achieved = reference
            errors, contacts = initial_errors, initial_contacts
            pin_errors, pins_satisfied = initial_pin_errors, initial_pins
            success = True
        else:
            solve_key = (
                np.asarray(reference.base_position, dtype=float).tobytes(),
                np.asarray(reference.base_quaternion_wxyz, dtype=float).tobytes(),
                np.asarray(reference.joint_positions, dtype=float).tobytes(), intent.tobytes(),
                tuple((name, pins[name].tobytes()) for name in sorted(pins)),
                np.asarray(clip.ground_plane.normal, dtype=float).tobytes(), float(clip.ground_plane.offset), cfg,
            )
            result = solved_cache.get(solve_key)
            if result is None:
                result = solve_pose(
                    robot, reference, clip.ground_plane, intent,
                    foot_targets=pins or None, scope="whole_body", reference=reference, settings=cfg,
                )
                solved_cache[solve_key] = result
            achieved = result.pose
            errors = np.asarray(result.foot_height_errors, dtype=float)
            contacts = np.asarray(result.contact_satisfied, dtype=bool)
            pin_errors, pins_satisfied = _pin_diagnostics(robot, achieved, pins, cfg.contact_tolerance_m)
            # The public flag is target satisfaction, not optimizer convergence.
            success = bool(result.success) and bool(np.all(pins_satisfied))

        joints[sample_index] = np.asarray(achieved.joint_positions, dtype=float)
        positions[sample_index] = np.asarray(achieved.base_position, dtype=float)
        quaternions[sample_index] = np.asarray(achieved.base_quaternion_wxyz, dtype=float)
        grounded[sample_index] = intent
        height_errors[sample_index] = errors
        contact_satisfied[sample_index] = contacts
        solver_success[sample_index] = success
        pinned[sample_index] = [name in pins for name in ("FL", "FR", "RL", "RR")]
        pin_position_errors[sample_index] = pin_errors

    return DenseTrajectory(
        timestamps=timestamps.copy(), joint_positions=joints, base_positions=positions,
        base_quaternions_wxyz=quaternions, grounded=grounded,
        foot_height_errors=height_errors, contact_satisfied=contact_satisfied,
        solver_success=solver_success, ground_plane=clip.ground_plane, pinned=pinned,
        pin_position_errors=pin_position_errors,
        format_version=clip.format_version, robot_id=clip.robot_id,
        joint_names=tuple(clip.joint_names), foot_names=tuple(clip.foot_names),
    )
