"""Clip authoring and source-file workflows through the real editor controller."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from robot_animator.app import TimelineController
from robot_animator.robot import load_go2
from robot_animator.serialization import load_clip
from robot_animator.session import EditorSession, initial_clip
from robot_animator.ui import PoseEditor


class TimelineControllerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.robot = load_go2()

    def setUp(self) -> None:
        import viser

        self.server = viser.ViserServer(port=0)
        self.session = EditorSession(initial_clip(self.robot), self.robot)
        self.editor = PoseEditor(self.session, self.robot, self.server)
        self.controller = TimelineController(self.session, self.robot, self.editor)

    def tearDown(self) -> None:
        self.editor.close()

    def _add_hold(self, timestamp: float) -> str:
        if self.session.selected_key_id is None:
            self.controller.select_key(self.session.clip.keyframes[-1].id)
        self.session.begin_edit_key()
        return self.session.commit_add(timestamp)

    def test_key_workflow_edits_and_exports_motion(self) -> None:
        """Edit, undo, and export a clip through the UI controller so saved motion reflects the authored keys."""
        initial_key = self.session.clip.keyframes[0].id
        preparation = self._add_hold(0.2)
        lift = self._add_hold(0.4)
        hold = self._add_hold(0.6)
        returned = self._add_hold(0.8)
        self.controller.regenerate()

        self.controller.key.value = preparation
        self.controller.key_time.value = 0.25
        self.controller.retime()
        self.controller.key.value = preparation
        self.controller.undo()
        self.assertEqual(self.session.selected_key_id, preparation)
        self.controller.redo()
        self.assertEqual(self.session.selected_key_id, preparation)
        self.controller.transition.value = "linear"
        self.controller.set_transition()
        self.assertEqual(self.session.clip.keyframes[1].time, 0.25)
        self.assertEqual(self.session.clip.keyframes[1].transition, "linear")
        self.controller.regenerate()

        self.controller.key.value = lift
        self.controller.duplicate_time.value = 0.5
        self.controller.duplicate()
        duplicate = self.session.selected_key_id
        assert duplicate is not None
        self.controller.key.value = duplicate
        self.controller.delete()
        self.assertEqual(tuple(key.id for key in self.session.clip.keyframes),
                         (initial_key, preparation, lift, hold, returned))
        self.controller.regenerate()

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "active.npz"
            self.controller.export_cache(str(output))
            trajectory = self.session.trajectory
            assert trajectory is not None
            with np.load(output, allow_pickle=False) as exported:
                np.testing.assert_array_equal(exported["timestamps"], trajectory.timestamps)
                np.testing.assert_array_equal(exported["joint_positions"], trajectory.joint_positions)
                np.testing.assert_array_equal(exported["base_positions"], trajectory.base_positions)
                np.testing.assert_array_equal(exported["grounded"], trajectory.grounded)


    def test_source_round_trip_and_malformed_load_preserve_open_clip(self) -> None:
        """Save and reload source without losing keys; invalid files must leave the open document intact."""
        self._add_hold(0.2)
        self.controller.regenerate()
        before = self.session.clip
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.json"
            malformed = Path(directory) / "bad.json"
            self.controller.save_source(str(source))
            saved = load_clip(source, self.robot)
            self.assertEqual([(key.id, key.time) for key in saved.keyframes],
                             [(key.id, key.time) for key in before.keyframes])

            self.controller.load_source(str(source))
            self.assertEqual([(key.id, key.time) for key in self.session.clip.keyframes],
                             [(key.id, key.time) for key in before.keyframes])

            malformed.write_text(json.dumps({"format_version": 999}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.controller.load_source(str(malformed))
            self.assertEqual([(key.id, key.time) for key in self.session.clip.keyframes],
                             [(key.id, key.time) for key in before.keyframes])


if __name__ == "__main__":
    unittest.main()
