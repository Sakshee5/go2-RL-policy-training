"""Independent requirement-based checks for the Go2 adapter and pose solver."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from robot_animator.ik import solve_pose
from robot_animator.motion import Pose
from robot_animator.robot import load_go2
from robot_animator.settings import Settings

from tests.fixtures import CANONICAL_FOOT_NAMES, CANONICAL_JOINT_NAMES, JOINT_LIMITS


CONTACT_TOLERANCE_M = 0.001
ORIENTATION_TOLERANCE_RAD = np.deg2rad(1.0)


def rotated_wxyz(axis: str, degrees: float) -> np.ndarray:
    xyzw = Rotation.from_euler(axis, degrees, degrees=True).as_quat()
    return xyzw[[3, 0, 1, 2]]


class Go2AdapterAndIKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.robot = load_go2()
        cls.stance = cls.robot.standing_pose()
        cls.plane = cls.robot.fixed_ground_plane
        cls.centres = cls.robot.foot_centers(cls.stance)

    def assertBounded(self, pose: Pose) -> None:
        self.assertTrue(np.all(np.isfinite(pose.joint_positions)))
        self.assertTrue(np.all(pose.joint_positions >= JOINT_LIMITS[:, 0] - 1e-12))
        self.assertTrue(np.all(pose.joint_positions <= JOINT_LIMITS[:, 1] + 1e-12))

    def test_mjcf_mapping_fixed_surface_floor_and_world_orientation(self) -> None:
        """Verify named joints and world-space feet so authored contacts refer to the intended limbs and ground."""
        self.assertEqual(self.robot.joint_names, CANONICAL_JOINT_NAMES)
        self.assertEqual(self.robot.foot_names, CANONICAL_FOOT_NAMES)
        np.testing.assert_allclose(self.robot.joint_limits, JOINT_LIMITS, atol=1e-12)
        np.testing.assert_allclose(self.robot.foot_radii, 0.022, atol=1e-12)
        np.testing.assert_allclose(self.plane.normal, (0.0, 0.0, 1.0), atol=1e-12)
        self.assertAlmostEqual(self.plane.offset, 0.0, places=12)
        np.testing.assert_allclose(self.centres[:, 2] - self.robot.foot_radii, 0.0, atol=CONTACT_TOLERANCE_M)

        yawed = Pose(
            self.stance.base_position.copy(), rotated_wxyz("z", 90), self.stance.joint_positions.copy()
        )
        expected = Rotation.from_euler("z", 90, degrees=True).apply(self.centres[0] - self.stance.base_position)
        np.testing.assert_allclose(
            self.robot.foot_centers(yawed)[0] - yawed.base_position, expected, atol=1e-10
        )

    def test_selected_leg_freezes_outside_chain_and_reports_incompatible_target(self) -> None:
        """Keep unselected limbs fixed and report impossible targets so local edits cannot silently move other legs."""
        selected = "RL"
        other = "FR"
        target = self.centres[2] + np.array((0.012, 0.0, 0.045))
        incompatible = self.centres[1] + np.array((0.10, 0.0, 0.0))
        result = solve_pose(
            self.robot, self.stance, self.plane, (False,) * 4,
            foot_targets={selected: target, other: incompatible},
            scope="selected_leg", selected_foot=selected,
        )
        np.testing.assert_array_equal(result.pose.base_position, self.stance.base_position)
        np.testing.assert_array_equal(result.pose.base_quaternion_wxyz, self.stance.base_quaternion_wxyz)
        np.testing.assert_array_equal(result.pose.joint_positions[:6], self.stance.joint_positions[:6])
        np.testing.assert_array_equal(result.pose.joint_positions[9:], self.stance.joint_positions[9:])
        self.assertIn(other, result.foot_target_errors)
        self.assertGreater(result.foot_target_errors[other], 0.05)
        self.assertFalse(result.success)
        self.assertIn("above tolerance", result.message)
        self.assertBounded(result.pose)

    def test_whole_body_trunk_translation_orientation_and_ground_slide(self) -> None:
        """Reach a trunk target while maintaining ground contact so whole-body edits respect contact intent."""
        target_position = self.stance.base_position + np.array((0.025, -0.012, 0.0))
        target_orientation = rotated_wxyz("z", 4.0)
        result = solve_pose(
            self.robot, self.stance, self.plane, (True, True, True, True),
            base_position_target=target_position, base_orientation_target=target_orientation,
            scope="whole_body",
        )
        self.assertTrue(result.success, result.message)
        self.assertLessEqual(result.base_position_error_m, CONTACT_TOLERANCE_M)
        self.assertLessEqual(result.base_orientation_error_rad, ORIENTATION_TOLERANCE_RAD)
        self.assertTrue(np.all(np.abs(result.foot_height_errors) <= CONTACT_TOLERANCE_M))
        # Grounding constrains only the surface height; horizontal motion is permitted.
        self.assertGreater(np.linalg.norm(result.pose.base_position[:2] - self.stance.base_position[:2]), 0.01)
        self.assertBounded(result.pose)

    def test_temporary_pin_holds_anchor_and_contact_seed_uses_direct_joint_edit(self) -> None:
        """Honor foot anchors after direct joint edits so solving does not discard the edited pose."""
        seed = self.robot.standing_pose()
        edited_joints = seed.joint_positions.copy()
        edited_joints[8] += 0.08  # direct RL calf slider edit, within the supplied bound
        seed = Pose(seed.base_position.copy(), seed.base_quaternion_wxyz.copy(), edited_joints)
        anchor = self.robot.foot_centers(seed)[0].copy()
        result = solve_pose(
            self.robot, seed, self.plane, (True, True, True, True),
            foot_targets={"FL": anchor}, reference=seed,
        )
        achieved_centres = self.robot.foot_centers(result.pose)
        self.assertTrue(result.success, result.message)
        self.assertLessEqual(result.foot_target_errors["FL"], CONTACT_TOLERANCE_M)
        np.testing.assert_allclose(achieved_centres[0], anchor, atol=CONTACT_TOLERANCE_M)
        self.assertTrue(np.all(np.abs(result.foot_height_errors) <= CONTACT_TOLERANCE_M))
        self.assertBounded(result.pose)

    def test_contact_consistent_reference_is_preserved_and_inputs_unchanged(self) -> None:
        """Leave a valid stance and its inputs unchanged so repeated solving cannot drift authored motion."""
        seed = self.robot.standing_pose()
        before_position = seed.base_position.copy()
        before_quaternion = seed.base_quaternion_wxyz.copy()
        before_joints = seed.joint_positions.copy()
        grounded = np.array((True, True, True, True), dtype=bool)
        result = solve_pose(self.robot, seed, self.plane, grounded, reference=seed)
        self.assertTrue(result.success, result.message)
        np.testing.assert_allclose(result.pose.base_position, seed.base_position, atol=1e-9)
        np.testing.assert_allclose(result.pose.base_quaternion_wxyz, seed.base_quaternion_wxyz, atol=1e-9)
        np.testing.assert_allclose(result.pose.joint_positions, seed.joint_positions, atol=1e-9)
        np.testing.assert_array_equal(seed.base_position, before_position)
        np.testing.assert_array_equal(seed.base_quaternion_wxyz, before_quaternion)
        np.testing.assert_array_equal(seed.joint_positions, before_joints)
        np.testing.assert_array_equal(grounded, (True, True, True, True))

    def test_unreachable_is_finite_bounded_honest_and_deterministic(self) -> None:
        """Report unreachable goals with bounded finite joints so failed edits remain safe to inspect."""
        request = self.centres[2] + np.array((2.0, 0.0, 1.0))
        kwargs = dict(
            foot_targets={"RL": request}, scope="selected_leg", selected_foot="RL",
            settings=Settings(max_nfev=80),
        )
        first = solve_pose(self.robot, self.stance, self.plane, (False,) * 4, **kwargs)
        second = solve_pose(self.robot, self.stance, self.plane, (False,) * 4, **kwargs)
        self.assertFalse(first.success, first.message)
        self.assertGreater(first.foot_target_errors["RL"], 0.1)
        self.assertTrue(np.all(np.isfinite(first.foot_height_errors)))
        self.assertTrue(np.isfinite(first.foot_target_errors["RL"]))
        self.assertBounded(first.pose)
        np.testing.assert_allclose(first.pose.base_position, second.pose.base_position, atol=1e-10)
        np.testing.assert_allclose(first.pose.base_quaternion_wxyz, second.pose.base_quaternion_wxyz, atol=1e-10)
        np.testing.assert_allclose(first.pose.joint_positions, second.pose.joint_positions, atol=1e-10)
        self.assertAlmostEqual(first.foot_target_errors["RL"], second.foot_target_errors["RL"], places=10)


if __name__ == "__main__":
    unittest.main()
