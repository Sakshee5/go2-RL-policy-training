"""Independent Go2 motion fixtures derived from the supplied MJCF."""

from __future__ import annotations

import numpy as np


CANONICAL_JOINT_NAMES = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
CANONICAL_FOOT_NAMES = ("FL", "FR", "RL", "RR")

# Fixed from assets/mujoco_xml/unitree_go2/xmls/go2.xml, in the order above.
JOINT_LIMITS = np.array(
    (
        (-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776),
        (-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776),
        (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776),
        (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776),
    ),
    dtype=float,
)


def make_pose(*, x: float = 0.0, joint_delta: float = 0.0, quaternion=None):
    """Return a valid neutral-ish Go2 pose without importing production code."""
    from robot_animator.motion import Pose

    base_quaternion = (1.0, 0.0, 0.0, 0.0) if quaternion is None else quaternion
    joints = np.mean(JOINT_LIMITS, axis=1) + joint_delta
    return Pose(
        base_position=np.array((x, 0.0, 0.32)),
        base_quaternion_wxyz=np.asarray(base_quaternion, dtype=float),
        joint_positions=joints,
    )


def make_clip(*, keyframes, sample_rate_hz: float = 50.0):
    """Build a source clip using the independently documented canonical order."""
    from robot_animator.motion import Clip, GroundPlane

    return Clip(
        format_version=1,
        robot_id="go2",
        joint_names=CANONICAL_JOINT_NAMES,
        foot_names=CANONICAL_FOOT_NAMES,
        ground_plane=GroundPlane(normal=np.array((0.0, 0.0, 1.0)), offset=0.0),
        sample_rate_hz=sample_rate_hz,
        keyframes=tuple(keyframes),
    )


def make_keyframe(*, identifier: str, time: float, pose=None, grounded=(True,) * 4, transition="smoothstep"):
    from robot_animator.motion import Keyframe

    return Keyframe(
        id=identifier,
        time=time,
        pose=make_pose() if pose is None else pose,
        grounded=tuple(grounded),
        transition=transition,
    )
