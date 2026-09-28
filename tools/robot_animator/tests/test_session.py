"""Requirement-focused validation for the viewer-independent editor session."""

from __future__ import annotations

import unittest

import numpy as np

from robot_animator.motion import DenseTrajectory, GroundPlane, Pose
from robot_animator.robot import load_go2
from robot_animator.session import EditorSession, initial_clip
from tests.fixtures import make_keyframe, make_clip, make_pose


class SessionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = load_go2()

    def setUp(self):
        self.session = EditorSession(initial_clip(self.robot), self.robot)

    def dense(self, timestamps=(0.0, 1.0), pose=None):
        pose = self.robot.standing_pose() if pose is None else pose
        n = len(timestamps)
        p = np.asarray(pose.joint_positions, dtype=float)
        b = np.asarray(pose.base_position, dtype=float)
        q = np.asarray(pose.base_quaternion_wxyz, dtype=float)
        return DenseTrajectory(
            np.asarray(timestamps, dtype=float), np.tile(p, (n, 1)),
            np.tile(b, (n, 1)), np.tile(q, (n, 1)),
            np.ones((n, 4), dtype=bool), np.zeros((n, 4)),
            np.ones((n, 4), dtype=bool), np.ones(n, dtype=bool),
            self.robot.fixed_ground_plane,
        )

    def test_initial_clip_is_valid_standing_key(self):
        clip = self.session.clip
        self.assertEqual(len(clip.keyframes), 1)
        self.assertEqual(clip.keyframes[0].time, 0.0)
        self.assertTrue(np.all(clip.keyframes[0].grounded))
        np.testing.assert_allclose(clip.keyframes[0].pose.joint_positions,
                                   self.robot.standing_pose().joint_positions)

    def test_clip_and_working_arrays_do_not_alias_session_state(self):
        clip = self.session.clip
        clip.keyframes[0].pose.base_position[0] = 99.0
        self.assertNotEqual(self.session.clip.keyframes[0].pose.base_position[0], 99.0)
        self.session.begin_edit_key()
        pose = self.session.working_pose
        assert pose is not None
        original_joint = float(pose.joint_positions[0])
        pose.joint_positions[0] += 0.1
        self.assertEqual(float(self.session.working_pose.joint_positions[0]), original_joint)

    def test_key_update_and_sample_edit_have_distinct_commit_semantics(self):
        original = self.session.clip.keyframes[0].pose.base_position.copy()
        self.session.begin_edit_key()
        pose = self.session.working_pose
        assert pose is not None
        pose.base_position[0] += 0.2
        self.session.set_working_pose(pose)
        self.session.commit_update()
        self.assertAlmostEqual(self.session.clip.keyframes[0].pose.base_position[0], original[0] + 0.2)
        revision = self.session.begin_generation()
        self.session.set_generated(self.dense(), revision)
        self.session.scrub(1)
        self.session.begin_edit_sample()
        pose = self.session.working_pose
        assert pose is not None
        pose.base_position[1] += 0.1
        self.session.set_working_pose(pose)
        with self.assertRaises(RuntimeError):
            self.session.commit_update()
        self.session.cancel_edit()

    def test_collision_failure_preserves_working_edit(self):
        self.session.begin_edit_key()
        pose = self.session.working_pose
        assert pose is not None
        pose.base_position[0] += 0.1
        self.session.set_working_pose(pose)
        before = self.session.working_pose.base_position.copy()
        with self.assertRaises(ValueError):
            self.session.commit_add(0.0)
        np.testing.assert_allclose(self.session.working_pose.base_position, before)
        self.assertEqual(self.session.edit_origin, "key")

    def test_navigation_and_document_operations_are_rejected_during_edit(self):
        self.session.begin_edit_key()
        calls = [
            lambda: self.session.select_key("key-000"),
            lambda: self.session.scrub(0),
            lambda: self.session.delete_key("key-000"),
            lambda: self.session.duplicate_key("key-000", 1.0),
            lambda: self.session.retime_key("key-000", 0.0),
            lambda: self.session.set_transition("key-000", "linear"),
            lambda: self.session.set_sample_rate_hz(25.0),
            lambda: self.session.begin_generation(),
            lambda: self.session.undo(),
            lambda: self.session.redo(),
        ]
        for call in calls:
            with self.subTest(call=call):
                with self.assertRaises(RuntimeError):
                    call()

    def test_delete_and_retime_protect_first_key_and_reject_collisions(self):
        with self.assertRaises(ValueError):
            self.session.delete_key("key-000")
        self.session.begin_edit_key()
        self.session.commit_add(1.0)
        key_id = self.session.selected_key_id
        assert key_id is not None
        with self.assertRaises(ValueError):
            self.session.retime_key("key-000", 1.0)
        with self.assertRaises(ValueError):
            self.session.retime_key(key_id, 0.0)
        with self.assertRaises(ValueError):
            self.session.duplicate_key("key-000", 1.0)

    def test_duplicate_hold_transition_timing_and_undo_redo(self):
        self.session.begin_edit_key()
        duplicate = self.session.commit_add(1.0)
        self.assertEqual(self.session.clip.keyframes[1].pose.base_position.tolist(),
                         self.session.clip.keyframes[0].pose.base_position.tolist())
        self.assertEqual(self.session.clip.keyframes[1].transition, "smoothstep")
        self.session.set_transition(duplicate, "linear")
        self.session.set_sample_rate_hz(25.0)
        self.assertTrue(self.session.can_undo)
        self.session.undo()
        self.assertEqual(self.session.clip.sample_rate_hz, 50.0)
        self.session.undo()
        self.assertEqual(self.session.clip.keyframes[1].transition, "smoothstep")
        self.session.redo()
        self.assertEqual(self.session.clip.keyframes[1].transition, "linear")

    def test_committed_changes_invalidate_cache_and_generation_failure_clears_preview(self):
        revision = self.session.begin_generation()
        trajectory = self.dense()
        self.session.set_generated(trajectory, revision)
        self.assertEqual(self.session.cache_state, "ready")
        self.session.set_transition("key-000", "linear")
        self.assertEqual(self.session.cache_state, "invalid")
        self.assertIsNone(self.session.trajectory)
        failed_revision = self.session.begin_generation()
        self.session.set_generation_failed("solver failed", failed_revision)
        self.assertEqual(self.session.cache_state, "failed")
        self.assertIsNone(self.session.trajectory)
        self.assertEqual(self.session.cache_error, "solver failed")

    def test_obsolete_generation_is_rejected(self):
        old_revision = self.session.begin_generation()
        self.session.set_sample_rate_hz(25.0)
        with self.assertRaises(RuntimeError):
            self.session.set_generated(self.dense(), old_revision)
        current_revision = self.session.begin_generation()
        with self.assertRaises(RuntimeError):
            self.session.set_generation_failed("old", old_revision)
        self.session.set_generated(self.dense(), current_revision)

    def test_uncommitted_edits_preserve_ready_cache_and_source(self):
        revision = self.session.begin_generation()
        self.session.set_generated(self.dense(), revision)
        source = self.session.clip
        self.session.begin_edit_key()
        pose = self.session.working_pose
        assert pose is not None
        pose.base_position[0] += 0.5
        self.session.set_working_pose(pose)
        self.assertEqual(self.session.cache_state, "ready")
        self.assertEqual(self.session.clip.keyframes[0].pose.base_position.tolist(),
                         source.keyframes[0].pose.base_position.tolist())
        self.session.cancel_edit()
        self.assertEqual(self.session.cache_state, "ready")

    def test_replace_clip_valid_starts_new_history_and_invalid_does_not_replace(self):
        self.session.begin_edit_key()
        self.session.commit_add(1.0)
        replacement = make_clip(keyframes=[make_keyframe(identifier="loaded", time=0.0)])
        self.session.replace_clip(replacement)
        self.assertEqual(self.session.clip.keyframes[0].id, "loaded")
        self.assertFalse(self.session.can_undo)
        before = self.session.clip
        malformed = make_clip(keyframes=[make_keyframe(identifier="bad", time=0.2)])
        with self.assertRaises(ValueError):
            self.session.replace_clip(malformed)
        after = self.session.clip
        self.assertEqual(after.keyframes[0].id, before.keyframes[0].id)
        np.testing.assert_allclose(after.keyframes[0].pose.base_position,
                                   before.keyframes[0].pose.base_position)
        self.assertEqual(after.keyframes[0].time, before.keyframes[0].time)


if __name__ == "__main__":
    unittest.main()
