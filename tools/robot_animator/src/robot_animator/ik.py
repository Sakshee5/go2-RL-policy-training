"""Bounded whole-pose editing and contact correction for Go2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .motion import CANONICAL_FOOT_NAMES, GroundPlane, Pose, validate_pose
from .robot import Go2Robot
from .settings import Settings


@dataclass(frozen=True)
class SolveResult:
    pose: Pose
    foot_height_errors: NDArray[np.float64]
    contact_satisfied: NDArray[np.bool_]
    foot_target_errors: dict[str, float]
    base_position_error_m: float
    base_orientation_error_rad: float
    success: bool
    optimizer_success: bool
    message: str


def _finite_vector(value: ArrayLike, shape: tuple[int, ...], name: str) -> NDArray[np.float64]:
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result.copy()


def _unit_quaternion(value: ArrayLike, name: str) -> NDArray[np.float64]:
    result = _finite_vector(value, (4,), name)
    if not np.isclose(np.linalg.norm(result), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError(f"{name} must be a normalized WXYZ quaternion")
    return result


def _grounded(value: ArrayLike) -> NDArray[np.bool_]:
    result = np.asarray(value)
    if result.shape != (4,) or not all(isinstance(item, (bool, np.bool_)) for item in result):
        raise ValueError("grounded must contain exactly four booleans in FL, FR, RL, RR order")
    return result.astype(bool, copy=True)


def _plane(plane: GroundPlane) -> tuple[NDArray[np.float64], float]:
    if not isinstance(plane, GroundPlane):
        raise ValueError("ground_plane must be a GroundPlane")
    normal = _finite_vector(plane.normal, (3,), "ground_plane.normal")
    if not np.isclose(np.linalg.norm(normal), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("ground_plane.normal must be unit length")
    if not isinstance(plane.offset, (int, float, np.integer, np.floating)) or not np.isfinite(plane.offset):
        raise ValueError("ground_plane.offset must be finite")
    return normal, float(plane.offset)


def _settings(value: Settings | None) -> Settings:
    result = Settings() if value is None else value
    if not isinstance(result, Settings):
        raise ValueError("settings must be a Settings")
    numeric = (
        result.contact_tolerance_m, result.orientation_tolerance_rad,
        result.position_target_weight_per_m, result.orientation_target_weight_per_rad,
        result.base_position_posture_weight_per_m,
        result.base_orientation_posture_weight_per_rad, result.joint_posture_weight_per_rad,
    )
    if (
        not all(isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, bool) and np.isfinite(item) and item > 0 for item in numeric)
        or isinstance(result.max_nfev, bool)
        or not isinstance(result.max_nfev, (int, np.integer))
        or result.max_nfev <= 0
    ):
        raise ValueError("settings weights, tolerances, and max_nfev must be positive")
    return result


def solve_pose(
    robot: Go2Robot,
    seed: Pose,
    ground_plane: GroundPlane,
    grounded: ArrayLike,
    *,
    foot_targets: Mapping[str, ArrayLike] | None = None,
    base_position_target: ArrayLike | None = None,
    base_orientation_target: ArrayLike | None = None,
    scope: Literal["whole_body", "selected_leg"] = "whole_body",
    selected_foot: str | None = None,
    reference: Pose | None = None,
    settings: Settings | None = None,
) -> SolveResult:
    """Solve requested world-space tasks with hard joint bounds.

    ``selected_leg`` exposes only the selected leg's three joints.  Tasks on
    fixed links are intentionally still evaluated and reported, so callers can
    show incompatible requests instead of silently changing the scope.
    """
    if not isinstance(robot, Go2Robot):
        raise ValueError("robot must be a Go2Robot")
    validate_pose(seed, robot.joint_limits)
    reference_pose = seed if reference is None else reference
    validate_pose(reference_pose, robot.joint_limits)
    normal, offset = _plane(ground_plane)
    grounded_values = _grounded(grounded)
    cfg = _settings(settings)
    if scope not in ("whole_body", "selected_leg"):
        raise ValueError("scope must be 'whole_body' or 'selected_leg'")
    if scope == "selected_leg" and selected_foot not in CANONICAL_FOOT_NAMES:
        raise ValueError("selected_leg scope requires a canonical selected_foot")
    if scope == "whole_body" and selected_foot is not None and selected_foot not in CANONICAL_FOOT_NAMES:
        raise ValueError("selected_foot must be canonical when supplied")

    targets: dict[str, NDArray[np.float64]] = {}
    if foot_targets is not None:
        if not isinstance(foot_targets, Mapping):
            raise ValueError("foot_targets must map canonical foot names to XYZ targets")
        for name, target in foot_targets.items():
            if name not in CANONICAL_FOOT_NAMES:
                raise ValueError(f"unknown foot target {name!r}")
            targets[name] = _finite_vector(target, (3,), f"foot_targets[{name!r}]")
    position_target = None if base_position_target is None else _finite_vector(base_position_target, (3,), "base_position_target")
    orientation_target = None if base_orientation_target is None else _unit_quaternion(base_orientation_target, "base_orientation_target")

    seed_position = _finite_vector(seed.base_position, (3,), "seed.base_position")
    seed_quaternion = _unit_quaternion(seed.base_quaternion_wxyz, "seed.base_quaternion_wxyz")
    seed_joints = _finite_vector(seed.joint_positions, (12,), "seed.joint_positions")
    ref_position = _finite_vector(reference_pose.base_position, (3,), "reference.base_position")
    ref_quaternion = _unit_quaternion(reference_pose.base_quaternion_wxyz, "reference.base_quaternion_wxyz")
    ref_joints = _finite_vector(reference_pose.joint_positions, (12,), "reference.joint_positions")
    seed_rotation = Rotation.from_quat(seed_quaternion[[1, 2, 3, 0]])
    reference_rotation = Rotation.from_quat(ref_quaternion[[1, 2, 3, 0]])

    # Variables are world translation, a left-composed world rotvec increment,
    # and only the enabled joints.  Reconstructing from a fresh seed preserves
    # all disabled qpos values exactly.
    if scope == "whole_body":
        variable_joint_indices = np.arange(12, dtype=int)
        x0 = np.concatenate((seed_position, np.zeros(3), seed_joints))
        lower = np.concatenate((np.full(6, -np.inf), robot.joint_limits[:, 0]))
        upper = np.concatenate((np.full(6, np.inf), robot.joint_limits[:, 1]))
    else:
        start = CANONICAL_FOOT_NAMES.index(selected_foot) * 3  # type: ignore[arg-type]
        variable_joint_indices = np.arange(start, start + 3, dtype=int)
        x0 = seed_joints[variable_joint_indices].copy()
        lower = robot.joint_limits[variable_joint_indices, 0].copy()
        upper = robot.joint_limits[variable_joint_indices, 1].copy()

    def pose_from_variables(variables: NDArray[np.float64]) -> Pose:
        if scope == "whole_body":
            current_position = variables[:3]
            rotation = Rotation.from_rotvec(variables[3:6]) * seed_rotation
            xyzw = rotation.as_quat()
            current_quaternion = xyzw[[3, 0, 1, 2]]
            current_joints = variables[6:18]
        else:
            current_position = seed_position
            current_quaternion = seed_quaternion
            current_joints = seed_joints.copy()
            current_joints[variable_joint_indices] = variables
        return Pose(current_position.copy(), current_quaternion.copy(), current_joints.copy())

    def residual(variables: NDArray[np.float64]) -> NDArray[np.float64]:
        pose = pose_from_variables(variables)
        centres = robot.foot_centers(pose)
        values: list[NDArray[np.float64]] = []
        for index, name in enumerate(CANONICAL_FOOT_NAMES):
            if name in targets:
                values.append(cfg.position_target_weight_per_m * (centres[index] - targets[name]))
        if position_target is not None:
            values.append(cfg.position_target_weight_per_m * (np.asarray(pose.base_position) - position_target))
        current_rotation = Rotation.from_quat(np.asarray(pose.base_quaternion_wxyz)[[1, 2, 3, 0]])
        if orientation_target is not None:
            target_rotation = Rotation.from_quat(orientation_target[[1, 2, 3, 0]])
            values.append(cfg.orientation_target_weight_per_rad * (current_rotation * target_rotation.inv()).as_rotvec())
        for index, is_grounded in enumerate(grounded_values):
            if is_grounded:
                height = float(normal @ centres[index] + offset - robot.foot_radii[index])
                values.append(np.asarray([cfg.position_target_weight_per_m * height]))
        # Keep every pose component near the explicit reference.  Components
        # outside a selected chain remain constant residuals, which makes the
        # objective and reported diagnostics faithful to every requested task.
        values.append(cfg.base_position_posture_weight_per_m * (np.asarray(pose.base_position) - ref_position))
        values.append(cfg.base_orientation_posture_weight_per_rad * (current_rotation * reference_rotation.inv()).as_rotvec())
        values.append(cfg.joint_posture_weight_per_rad * (np.asarray(pose.joint_positions) - ref_joints))
        return np.concatenate(values)

    solved = least_squares(residual, x0, jac="2-point", bounds=(lower, upper), max_nfev=cfg.max_nfev, method="trf")
    achieved = pose_from_variables(np.asarray(solved.x, dtype=float))
    centres = robot.foot_centers(achieved)
    heights = np.asarray(normal @ centres.T + offset - robot.foot_radii, dtype=float)
    contacts = np.logical_or(~grounded_values, np.abs(heights) <= cfg.contact_tolerance_m)
    target_errors = {
        name: float(np.linalg.norm(centres[CANONICAL_FOOT_NAMES.index(name)] - target))
        for name, target in targets.items()
    }
    base_position_error = 0.0 if position_target is None else float(np.linalg.norm(np.asarray(achieved.base_position) - position_target))
    achieved_rotation = Rotation.from_quat(np.asarray(achieved.base_quaternion_wxyz)[[1, 2, 3, 0]])
    base_orientation_error = (
        0.0 if orientation_target is None else float(np.linalg.norm((achieved_rotation * Rotation.from_quat(orientation_target[[1, 2, 3, 0]]).inv()).as_rotvec()))
    )
    constraints_ok = bool(
        np.all(contacts)
        and all(error <= cfg.contact_tolerance_m for error in target_errors.values())
        and base_position_error <= cfg.contact_tolerance_m
        and base_orientation_error <= cfg.orientation_tolerance_rad
    )
    message = str(solved.message)
    if not constraints_ok:
        message = f"{message}; requested constraints remain above tolerance"
    return SolveResult(
        pose=achieved,
        foot_height_errors=heights.copy(),
        contact_satisfied=contacts.astype(bool, copy=True),
        foot_target_errors=target_errors,
        base_position_error_m=base_position_error,
        base_orientation_error_rad=base_orientation_error,
        success=constraints_ok,
        optimizer_success=bool(solved.success),
        message=message,
    )
