"""Headless motion-authoring core for the Go2 research prototype."""

from .motion import (
    CANONICAL_FOOT_NAMES,
    CANONICAL_JOINT_NAMES,
    Clip,
    DenseTrajectory,
    GroundPlane,
    Keyframe,
    Pose,
    interpolate_keyframes,
    interpolate_pose,
    sample_timestamps,
    validate_clip,
    validate_pose,
)
from .settings import Settings

__all__ = [
    "CANONICAL_FOOT_NAMES",
    "CANONICAL_JOINT_NAMES",
    "Clip",
    "DenseTrajectory",
    "GroundPlane",
    "Keyframe",
    "Pose",
    "Settings",
    "interpolate_keyframes",
    "interpolate_pose",
    "sample_timestamps",
    "validate_clip",
    "validate_pose",
]
