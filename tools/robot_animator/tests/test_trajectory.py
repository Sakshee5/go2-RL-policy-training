"""Independent requirement-based checks for headless dense generation.

The sparse examples here are built from the frozen Go2 stance and contracts,
not from trajectory implementation output.
"""

from __future__ import annotations

import unittest

import numpy as np

from robot_animator.motion import Clip, Keyframe, Pose
from robot_animator.robot import load_go2
from robot_animator.settings import Settings


CONTACT_TOLERANCE_M = 0.001


def _pose_like(source: Pose, *, position_delta=(0.0, 0.0, 0.0), joint_delta=None, quaternion=None) -> Pose:
    joints = np.asarray(source.joint_positions, dtype=float).copy()
    if joint_delta is not None:
        joints += np.asarray(joint_delta, dtype=float)
    return Pose(
        np.asarray(source.base_position, dtype=float) + np.asarray(position_delta, dtype=float),
        np.asarray(source.base_quaternion_wxyz if quaternion is None else quaternion, dtype=float),
        joints,
    )


class HeadlessTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.robot = load_go2()
        cls.stance = cls.robot.standing_pose()

    def clip(self, *keys: Keyframe, rate: float = 10.0, plane=None) -> Clip:
        return Clip(
            format_version=1,
            robot_id="go2",
            joint_names=self.robot.joint_names,
            foot_names=self.robot.foot_names,
            ground_plane=self.robot.fixed_ground_plane if plane is None else plane,
            sample_rate_hz=rate,
            keyframes=tuple(keys),
        )

    def key(self, identifier: str, time: float, pose: Pose, grounded=(True, True, True, True), transition="smoothstep") -> Keyframe:
        return Keyframe(identifier, time, pose, np.asarray(grounded, dtype=bool), transition)

    def assert_bounded(self, trajectory) -> None:
        self.assertTrue(np.all(np.isfinite(trajectory.joint_positions)))
        self.assertTrue(np.all(trajectory.joint_positions >= self.robot.joint_limits[:, 0] - 1e-12))
        self.assertTrue(np.all(trajectory.joint_positions <= self.robot.joint_limits[:, 1] + 1e-12))


    def test_contact_endpoint_rule_and_shared_ground_correction_preserve_source(self) -> None:
        """Enforce grounded foot heights throughout interpolation without rewriting the authored source poses."""
        from robot_animator.trajectory import generate_trajectory

        lifted = _pose_like(self.stance, position_delta=(0.0, 0.0, 0.05))
        clip = self.clip(
            self.key("ground", 0.0, self.stance, grounded=(True, False, False, False)),
            self.key("raised", 0.55, lifted, grounded=(True, False, False, False)),
        )
        source_position = np.asarray(lifted.base_position).copy()
        source_joints = np.asarray(lifted.joint_positions).copy()
        result = generate_trajectory(clip, self.robot)
        start = int(np.flatnonzero(result.timestamps == 0.0)[0])
        end = int(np.flatnonzero(result.timestamps == 0.55)[0])
        interior = (result.timestamps > 0.0) & (result.timestamps < 0.55)
        self.assertTrue(result.grounded[start, 0])
        self.assertTrue(result.grounded[end, 0])
        self.assertTrue(np.all(result.grounded[interior, 0]))
        self.assertTrue(np.all(np.abs(result.foot_height_errors[:, 0]) <= CONTACT_TOLERANCE_M))
        self.assertTrue(np.all(result.contact_satisfied[:, 0]))
        np.testing.assert_array_equal(lifted.base_position, source_position)
        np.testing.assert_array_equal(lifted.joint_positions, source_joints)

    def test_endpoint_contact_intent_uses_own_key_and_authored_hold_does_not_drift(self) -> None:
        """Respect contact changes at key boundaries and preserve holds so playback cannot drift or change intent early."""
        from robot_animator.trajectory import generate_trajectory

        clip = self.clip(
            self.key("start", 0.0, self.stance, grounded=(True, False, False, False)),
            self.key("hold", 0.5, self.stance, grounded=(True, False, False, False)),
            self.key("change", 1.0, self.stance, grounded=(False, False, False, False)),
        )
        result = generate_trajectory(clip, self.robot)
        np.testing.assert_array_equal(result.grounded[result.timestamps == 0.0][0], (True, False, False, False))
        np.testing.assert_array_equal(result.grounded[result.timestamps == 0.5][0], (True, False, False, False))
        np.testing.assert_array_equal(result.grounded[result.timestamps == 1.0][0], (False, False, False, False))
        hold = (result.timestamps >= 0.0) & (result.timestamps <= 0.5)
        count = int(np.count_nonzero(hold))
        np.testing.assert_allclose(result.base_positions[hold], np.tile(self.stance.base_position, (count, 1)), atol=1e-8)
        np.testing.assert_allclose(result.base_quaternions_wxyz[hold], np.tile(self.stance.base_quaternion_wxyz, (count, 1)), atol=1e-8)
        np.testing.assert_allclose(result.joint_positions[hold], np.tile(self.stance.joint_positions, (count, 1)), atol=1e-8)

    def test_repeated_generation_is_deterministic_and_unmet_contacts_are_truthful_bounded(self) -> None:
        """Expose unmet contacts and bounded repeatable output so solver failure is not mistaken for valid motion."""
        from robot_animator.trajectory import generate_trajectory

        inconsistent = _pose_like(self.stance, position_delta=(0.0, 0.0, 0.2))
        clip = self.clip(
            self.key("stand", 0.0, self.stance),
            self.key("bad-numerical-budget", 0.4, inconsistent),
        )
        constrained = Settings(max_nfev=1)
        first = generate_trajectory(clip, self.robot, constrained)
        second = generate_trajectory(clip, self.robot, constrained)
        for name in ("timestamps", "joint_positions", "base_positions", "base_quaternions_wxyz", "grounded", "foot_height_errors", "contact_satisfied", "solver_success"):
            np.testing.assert_allclose(np.asarray(getattr(first, name)), np.asarray(getattr(second, name)), atol=1e-10)
        expected_flags = np.logical_or(~np.asarray(first.grounded, dtype=bool), np.abs(first.foot_height_errors) <= CONTACT_TOLERANCE_M)
        np.testing.assert_array_equal(first.contact_satisfied, expected_flags)
        np.testing.assert_array_equal(first.solver_success, np.all(expected_flags, axis=1))
        self.assertFalse(np.all(first.solver_success), "max_nfev=1 should report an unmet numerical solve for this lifted source")
        self.assert_bounded(first)


if __name__ == "__main__":
    unittest.main()
