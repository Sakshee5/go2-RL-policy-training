"""Sparse-motion timing and orientation semantics."""

from __future__ import annotations

import unittest

import numpy as np

from tests.fixtures import make_clip, make_keyframe, make_pose

from robot_animator.motion import interpolate_keyframes, interpolate_pose, sample_timestamps


class MotionContractTests(unittest.TestCase):


    def test_interpolation_uses_endpoints_and_shared_smoothstep_progress(self) -> None:
        """Preserve authored endpoints and easing so sampled poses follow the requested motion."""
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
        """Follow the shortest physical orientation arc so equivalent quaternion signs cannot spin the robot."""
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
        """Keep off-grid key times without duplicate timestamps so playback preserves authored timing."""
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


if __name__ == "__main__":
    unittest.main()
