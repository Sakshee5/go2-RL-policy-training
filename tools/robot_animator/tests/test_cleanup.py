"""Independent cleanup-extension contracts for pins, dirty preview, and names."""
from __future__ import annotations

from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from robot_animator.app import TimelineController
from robot_animator.motion import Keyframe
from robot_animator.robot import load_go2
from robot_animator.serialization import export_npz, load_clip, save_clip
from robot_animator.session import EditorSession, initial_clip
from robot_animator.trajectory import generate_trajectory
from robot_animator.ui import PoseEditor


class CleanupContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.robot = load_go2()

    def test_pins_roundtrip_cancel_commit_duplicate_history_and_dense_scope(self):
        session = EditorSession(initial_clip(self.robot), self.robot)
        raw_center = self.robot.foot_centers(session.clip.keyframes[0].pose)[0]
        anchor = raw_center + np.array([0.02, 0.0, 0.0])
        session.begin_edit_key(); session.set_working_pin_targets({"FL": anchor})
        session.cancel_edit(); self.assertEqual(session.clip.keyframes[0].pin_targets, {})
        session.begin_edit_key(); session.set_working_pin_targets({"FL": anchor}); session.commit_update()
        self.assertIn("FL", session.clip.keyframes[0].pin_targets)
        copied = session.duplicate_key("key-000", 0.2)
        self.assertIn("FL", next(k for k in session.clip.keyframes if k.id == copied).pin_targets)
        session.undo(); self.assertEqual(len(session.clip.keyframes), 1)
        session.redo(); self.assertEqual(len(session.clip.keyframes), 2)
        trajectory = generate_trajectory(session.clip, self.robot)
        exact = np.flatnonzero(trajectory.timestamps == 0.0)[0]
        interior = (trajectory.timestamps > 0.0) & (trajectory.timestamps < 0.2)
        self.assertTrue(trajectory.pinned[exact, 0])
        self.assertFalse(np.any(trajectory.pinned[interior]))
        np.testing.assert_allclose(self.robot.foot_centers(trajectory.pose_at(exact))[0], anchor, atol=1e-3)
        middle = int(np.flatnonzero(interior)[0])
        np.testing.assert_allclose(self.robot.foot_centers(trajectory.pose_at(middle))[0], raw_center, atol=1e-3)
        self.assertTrue(np.all(trajectory.pin_position_errors[~trajectory.pinned] == 0.0))
        with tempfile.TemporaryDirectory() as directory:
            source, dense = Path(directory) / "old.json", Path(directory) / "pins.npz"
            save_clip(session.clip, source, self.robot)
            self.assertIn("pin_targets", source.read_text())
            restored = load_clip(source, self.robot)
            np.testing.assert_allclose(restored.keyframes[0].pin_targets["FL"], anchor)
            export_npz(trajectory, dense)
            with np.load(dense, allow_pickle=False) as data:
                self.assertEqual(data["pinned"].dtype.kind, "b")
                self.assertNotEqual(data["pin_position_errors"].dtype.kind, "O")
            legacy = Path(directory) / "legacy.json"
            payload = json.loads(source.read_text())
            for key in payload["keyframes"]: key.pop("pin_targets", None)
            legacy.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(load_clip(legacy, self.robot).keyframes[0].pin_targets, {})

        bad = EditorSession(initial_clip(self.robot), self.robot)
        # The same FL is grounded and pinned 0.2 m above its fixed surface:
        # translation/sliding cannot satisfy both constraints simultaneously.
        bad.begin_edit_key(); bad.set_working_pin_targets({"FL": raw_center + np.array([0.0, 0.0, 0.2])}); bad.commit_update()
        unmet = generate_trajectory(bad.clip, self.robot)
        self.assertFalse(unmet.solver_success[0])
        self.assertTrue(np.all(np.isfinite(unmet.pin_position_errors)))
        self.assertTrue(np.all(unmet.joint_positions >= self.robot.joint_limits[:, 0]))
        self.assertTrue(np.all(unmet.joint_positions <= self.robot.joint_limits[:, 1]))

    def test_rename_cache_duplicate_suggestion_and_dirty_explicit_generation(self):
        import viser
        server = viser.ViserServer(port=0)
        try:
            session = EditorSession(initial_clip(self.robot), self.robot)
            editor = PoseEditor(session, self.robot, server)
            controller = TimelineController(session, self.robot, editor)
            self.assertEqual(session.cache_state, "invalid")
            self.assertTrue(controller.generate_button.disabled is False)
            with self.assertRaises(RuntimeError): controller.export_cache("/tmp/no-cache.npz")
            session.begin_edit_key(); first = session.commit_add(0.02)
            session.begin_edit_key(); second = session.commit_add(0.04)
            self.assertAlmostEqual(session.suggest_duplicate_time("key-000"), 0.06)
            controller.select_key(first)
            controller.regenerate()
            ready = session.trajectory
            assert ready is not None
            session.rename_key(first, "preparation")
            self.assertEqual(session.selected_key_id, "preparation")
            self.assertEqual(session.cache_state, "ready")
            np.testing.assert_array_equal(session.trajectory.timestamps, ready.timestamps)
            session.undo(); self.assertEqual(session.selected_key_id, first)
            session.redo(); self.assertEqual(session.selected_key_id, "preparation")
            with self.assertRaises(ValueError): session.rename_key("preparation", " ")
            with self.assertRaises(ValueError): session.rename_key("preparation", second)
        finally:
            server.stop()


if __name__ == "__main__": unittest.main()
