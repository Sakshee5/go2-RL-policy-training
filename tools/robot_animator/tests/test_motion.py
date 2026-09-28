"""Independent semantic checks for T1 sparse-motion records and interpolation."""

from __future__ import annotations

import subprocess
import sys
import unittest

import numpy as np

from tests.fixtures import (
    CANONICAL_FOOT_NAMES,
    CANONICAL_JOINT_NAMES,
    JOINT_LIMITS,
    make_clip,
    make_keyframe,
    make_pose,
)

from robot_animator.motion import (
    Clip,
    GroundPlane,
    Keyframe,
    Pose,
    interpolate_keyframes,
    interpolate_pose,
    sample_timestamps,
    validate_clip,
    validate_pose,
)


class MotionContractTests(unittest.TestCase):
    def test_valid_static_and_multikey_clips_validate(self) -> None:
        static = make_clip(keyframes=[make_keyframe(identifier="stand", time=0.0)])
        validate_clip(static, JOINT_LIMITS)
        self.assertEqual(sample_timestamps(static).tolist(), [0.0])

        moving = make_clip(keyframes=[
            make_keyframe(identifier="stand", time=0.0, transition="linear"),
            make_keyframe(identifier="lean", time=0.4, pose=make_pose(x=0.1)),
        ])
        validate_clip(moving, JOINT_LIMITS)

    def test_validation_rejects_malformed_pose_and_clip_records(self) -> None:
        invalid_poses = (
            Pose(np.zeros(2), np.array((1.0, 0.0, 0.0, 0.0)), np.zeros(12)),
            Pose(np.zeros(3), np.array((2.0, 0.0, 0.0, 0.0)), np.zeros(12)),
            Pose(np.zeros(3), np.array((1.0, 0.0, 0.0, 0.0)), np.full(12, np.nan)),
            Pose(np.zeros(3), np.array((1.0, 0.0, 0.0, 0.0)), JOINT_LIMITS[:, 1] + 1e-4),
        )
        for pose in invalid_poses:
            with self.subTest(pose=pose):
                with self.assertRaises(ValueError):
                    validate_pose(pose, JOINT_LIMITS)

        valid_key = make_keyframe(identifier="a", time=0.0)
        invalid_clips = (
            make_clip(keyframes=[valid_key], sample_rate_hz=0.0),
            Clip(1, "go2", CANONICAL_JOINT_NAMES[::-1], CANONICAL_FOOT_NAMES,
                 GroundPlane(np.array((0.0, 0.0, 1.0)), 0.0), 50.0, (valid_key,)),
            Clip(1, "go2", CANONICAL_JOINT_NAMES, CANONICAL_FOOT_NAMES[::-1],
                 GroundPlane(np.array((0.0, 0.0, 1.0)), 0.0), 50.0, (valid_key,)),
            make_clip(keyframes=[valid_key, make_keyframe(identifier="b", time=0.0)]),
            make_clip(keyframes=[valid_key, make_keyframe(identifier="a", time=0.2)]),
            make_clip(keyframes=[make_keyframe(identifier="a", time=0.1)]),
            make_clip(keyframes=[valid_key, make_keyframe(identifier="b", time=float("nan"))]),
            make_clip(keyframes=[make_keyframe(identifier="a", time=0.0, grounded=(True, False))]),
            make_clip(keyframes=[make_keyframe(identifier="a", time=0.0, transition="bezier")]),
        )
        for clip in invalid_clips:
            with self.subTest(clip=clip):
                with self.assertRaises(ValueError):
                    validate_clip(clip, JOINT_LIMITS)

    def test_interpolation_uses_endpoints_and_shared_smoothstep_progress(self) -> None:
        start = make_pose(x=0.0, joint_delta=0.0)
        end = make_pose(x=2.0, joint_delta=0.2)
        np.testing.assert_allclose(interpolate_pose(start, end, 0.0).base_position, start.base_position)
        np.testing.assert_allclose(interpolate_pose(start, end, 1.0).joint_positions, end.joint_positions)

        left = make_keyframe(identifier="left", time=0.0, pose=start, transition="smoothstep")
        right = make_keyframe(identifier="right", time=2.0, pose=end)
        quarter = interpolate_keyframes(left, right, 0.5)
        # smoothstep(0.25) = 0.15625: deliberately distinct from linear 0.25.
        self.assertAlmostEqual(float(quarter.base_position[0]), 0.3125)
        np.testing.assert_allclose(quarter.joint_positions, start.joint_positions + 0.15625 * 0.2)
        midpoint = interpolate_keyframes(left, right, 1.0)
        self.assertAlmostEqual(float(midpoint.base_position[0]), 1.0)

    def test_quaternion_shortest_arc_maps_base_vectors_to_world(self) -> None:
        start = make_pose(quaternion=(1.0, 0.0, 0.0, 0.0))
        # Same physical endpoint as a +90 degree Z rotation, with an opposite sign.
        end = make_pose(quaternion=(-np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)))
        result = interpolate_pose(start, end, 0.5)
        w, x, y, z = result.base_quaternion_wxyz
        rotation = np.array(
            ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
             (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
             (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))),
        )
        np.testing.assert_allclose(rotation @ np.array((1.0, 0.0, 0.0)),
                                   np.array((np.sqrt(0.5), np.sqrt(0.5), 0.0)), atol=1e-10)

    def test_sample_grid_keeps_exact_keys_and_merges_regular_duplicates(self) -> None:
        clip = make_clip(keyframes=[
            make_keyframe(identifier="start", time=0.0),
            make_keyframe(identifier="grid-key", time=0.02),
            make_keyframe(identifier="off-grid-key", time=0.035),
            make_keyframe(identifier="end", time=0.05),
        ])
        timestamps = sample_timestamps(clip)
        self.assertTrue(np.all(np.diff(timestamps) > 0.0))
        self.assertEqual(np.count_nonzero(np.isclose(timestamps, 0.02, atol=1e-12)), 1)
        np.testing.assert_allclose(timestamps, np.array((0.0, 0.02, 0.035, 0.04, 0.05)), atol=1e-12)

    def test_headless_motion_module_does_not_import_ui_or_mujoco(self) -> None:
        probe = (
            "import importlib, sys; importlib.import_module('robot_animator.motion'); "
            "assert not any(n == 'viser' or n.startswith('viser.') for n in sys.modules); "
            "assert not any(n == 'mujoco' or n.startswith('mujoco.') for n in sys.modules)"
        )
        completed = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=False
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
