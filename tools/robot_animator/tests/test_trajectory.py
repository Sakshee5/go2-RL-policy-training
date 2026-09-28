"""Independent requirement-based checks for headless dense generation.

The sparse examples here are built from the frozen Go2 stance and contracts,
not from trajectory implementation output.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from robot_animator.motion import Clip, GroundPlane, Keyframe, Pose, interpolate_keyframes
from robot_animator.robot import load_go2
from robot_animator.settings import Settings


CONTACT_TOLERANCE_M = 0.001


def _yaw_wxyz(degrees: float) -> np.ndarray:
    xyzw = Rotation.from_euler("z", degrees, degrees=True).as_quat()
    return xyzw[[3, 0, 1, 2]]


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

    def territory_marking_clip(self) -> Clip:
        """A small authored stand → prepare → hind lift/lean → hold → return clip."""
        prepare = _pose_like(self.stance, position_delta=(0.012, 0.0, 0.0))
        lift_joints = np.zeros(12)
        lift_joints[7] = -0.16  # RL thigh, within its documented range from stance.
        lift_joints[8] = 0.22   # RL calf raises the hind foot.
        lifted = _pose_like(
            prepare, position_delta=(0.006, 0.0, 0.0), joint_delta=lift_joints,
            quaternion=Rotation.from_euler("y", 4.0, degrees=True).as_quat()[[3, 0, 1, 2]],
        )
        return self.clip(
            self.key("stand", 0.0, self.stance, transition="smoothstep"),
            self.key("prepare", 0.6, prepare, transition="linear"),
            self.key("lean-lift", 1.2, lifted, grounded=(True, True, False, True), transition="smoothstep"),
            self.key("hold", 1.8, lifted, grounded=(True, True, False, True), transition="linear"),
            self.key("return", 2.4, self.stance),
            rate=50.0,
        )

    def test_one_key_is_one_static_sample(self) -> None:
        from robot_animator.trajectory import generate_trajectory

        clip = self.clip(self.key("stand", 0.0, self.stance))
        result = generate_trajectory(clip, self.robot)
        np.testing.assert_array_equal(result.timestamps, [0.0])
        np.testing.assert_allclose(result.base_positions[0], self.stance.base_position, atol=1e-9)
        np.testing.assert_allclose(result.base_quaternions_wxyz[0], self.stance.base_quaternion_wxyz, atol=1e-9)
        np.testing.assert_allclose(result.joint_positions[0], self.stance.joint_positions, atol=1e-9)
        np.testing.assert_array_equal(result.grounded, [[True, True, True, True]])
        self.assertTrue(np.all(result.contact_satisfied))

    def test_exact_keys_and_both_transition_presets_interpolate_pose_and_quaternion(self) -> None:
        from robot_animator.trajectory import generate_trajectory

        first = self.stance
        second = _pose_like(first, position_delta=(0.14, 0.0, 0.0), quaternion=_yaw_wxyz(40), joint_delta=np.full(12, 0.02))
        third = _pose_like(second, position_delta=(0.10, -0.04, 0.0), quaternion=_yaw_wxyz(80), joint_delta=np.full(12, -0.01))
        clip = self.clip(
            self.key("a", 0.0, first, grounded=(False,) * 4, transition="linear"),
            self.key("b", 0.73, second, grounded=(False,) * 4, transition="smoothstep"),
            self.key("c", 1.46, third, grounded=(False,) * 4),
        )
        result = generate_trajectory(clip, self.robot)
        for key in clip.keyframes:
            index = int(np.flatnonzero(result.timestamps == key.time)[0])
            np.testing.assert_allclose(result.base_positions[index], key.pose.base_position, atol=1e-10)
            np.testing.assert_allclose(result.base_quaternions_wxyz[index], key.pose.base_quaternion_wxyz, atol=1e-10)
            np.testing.assert_allclose(result.joint_positions[index], key.pose.joint_positions, atol=1e-10)
        # 0.3 lies in the linear segment; 1.0 lies in the smoothstep segment.
        for time, start, end in ((0.3, clip.keyframes[0], clip.keyframes[1]), (1.0, clip.keyframes[1], clip.keyframes[2])):
            index = int(np.argmin(np.abs(result.timestamps - time)))
            self.assertAlmostEqual(result.timestamps[index], time, places=12)
            expected = interpolate_keyframes(start, end, time)
            np.testing.assert_allclose(result.base_positions[index], expected.base_position, atol=1e-10)
            np.testing.assert_allclose(result.base_quaternions_wxyz[index], expected.base_quaternion_wxyz, atol=1e-10)
            np.testing.assert_allclose(result.joint_positions[index], expected.joint_positions, atol=1e-10)

    def test_contact_endpoint_rule_and_shared_ground_correction_preserve_source(self) -> None:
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

    def test_short_territory_marking_fixture_has_50hz_grid_and_valid_diagnostics(self) -> None:
        from robot_animator.trajectory import generate_trajectory

        clip = self.territory_marking_clip()
        source_joints = [np.asarray(key.pose.joint_positions).copy() for key in clip.keyframes]
        result = generate_trajectory(clip, self.robot)
        self.assertEqual(len(result.timestamps), 121)
        for key in clip.keyframes:
            self.assertTrue(np.any(result.timestamps == key.time))
        self.assertEqual(result.grounded.shape, (121, 4))
        self.assertEqual(result.foot_height_errors.shape, (121, 4))
        self.assertEqual(result.contact_satisfied.shape, (121, 4))
        self.assertEqual(result.solver_success.shape, (121,))
        self.assertTrue(np.all(np.isfinite(result.foot_height_errors)))
        self.assert_bounded(result)
        for key, before in zip(clip.keyframes, source_joints):
            np.testing.assert_array_equal(key.pose.joint_positions, before)

    def test_headless_cli_json_to_npz_matches_direct_generation(self) -> None:
        from robot_animator.serialization import save_clip
        from robot_animator.trajectory import generate_trajectory

        clip = self.clip(
            self.key("stand", 0.0, self.stance),
            self.key("return", 0.37, self.stance, transition="linear"),
        )
        direct = generate_trajectory(clip, self.robot)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.json"
            output = Path(directory) / "dense.npz"
            save_clip(clip, source, self.robot)
            completed = subprocess.run(
                [sys.executable, "-m", "robot_animator.headless", str(source), str(output)],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("samples:", completed.stdout)
            self.assertIn("ground-contact flags:", completed.stdout)
            self.assertIn("pin flags:", completed.stdout)
            self.assertIn("constraint failures:", completed.stdout)
            self.assertTrue(output.is_file())
            with np.load(output, allow_pickle=False) as exported:
                np.testing.assert_array_equal(exported["timestamps"], direct.timestamps)
                np.testing.assert_allclose(exported["joint_positions"], direct.joint_positions, atol=1e-12)
                np.testing.assert_array_equal(exported["grounded"], direct.grounded)


if __name__ == "__main__":
    unittest.main()
