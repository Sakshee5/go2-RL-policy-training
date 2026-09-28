"""Integration checks for clip workflow against the real session/cache stack."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from robot_animator.app import TimelineController
import robot_animator.app as app_module
from robot_animator.motion import Pose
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

    def test_key_workflow_regenerates_and_export_is_the_active_cache(self) -> None:
        preparation = self._add_hold(0.2)
        lift = self._add_hold(0.4)
        hold = self._add_hold(0.6)
        returned = self._add_hold(0.8)
        self.controller.regenerate()
        self.assertEqual(len(self.session.clip.keyframes), 5)
        self.assertEqual(self.session.cache_state, "ready")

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
        self.assertEqual(self.session.cache_state, "ready")

        self.controller.key.value = lift
        self.controller.duplicate_time.value = 0.5
        self.controller.duplicate()
        duplicate = self.session.selected_key_id
        assert duplicate is not None
        self.controller.key.value = duplicate
        self.controller.delete()
        self.assertEqual(tuple(key.id for key in self.session.clip.keyframes),
                         ("key-000", preparation, lift, hold, returned))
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

    def test_selection_scrub_edit_lock_and_playback_use_real_cached_timestamps(self) -> None:
        key = self._add_hold(0.2)
        self.controller.regenerate()
        self.controller.select_key(key)
        self.assertEqual(self.session.selected_key_id, key)
        self.assertEqual(self.session.playhead_time, 0.2)

        trajectory = self.session.trajectory
        assert trajectory is not None
        index = min(3, len(trajectory.timestamps) - 1)
        expected_time = float(trajectory.timestamps[index])
        self.controller.scrub_index(index)
        self.assertIsNone(self.session.selected_key_id)
        self.assertEqual(self.session.playhead_time, expected_time)

        self.controller.begin_edit_sample()
        self.assertTrue(self.controller.scrub_button.disabled)
        self.assertTrue(self.controller.play_button.disabled)
        self.assertTrue(self.controller.key.disabled)
        self.assertTrue(self.controller.save_button.disabled)
        self.assertTrue(self.controller.load_button.disabled)
        self.assertTrue(self.controller.export_button.disabled)
        with self.assertRaises(RuntimeError):
            self.controller.scrub_index(0)
        self.editor.cancel_edit()

        self.controller.start()
        self.controller.toggle_play()
        self.controller.tick(now=10.0)
        for tick in (10.003, 10.006, 10.009, 10.012, 10.015, 10.018, 10.021):
            self.controller.tick(now=tick)
        self.assertEqual(self.session.playhead_time, 0.02)
        self.controller.repeat.value = True
        self.controller._repeat = True
        self.controller.tick(now=11.0)
        self.assertEqual(self.session.playhead_time, 0.0)

    def test_source_round_trip_and_malformed_load_preserve_open_clip(self) -> None:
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
            self.assertEqual(self.session.cache_state, "invalid")
            self.assertEqual([(key.id, key.time) for key in self.session.clip.keyframes],
                             [(key.id, key.time) for key in before.keyframes])

            malformed.write_text(json.dumps({"format_version": 999}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.controller.load_source(str(malformed))
            self.assertEqual([(key.id, key.time) for key in self.session.clip.keyframes],
                             [(key.id, key.time) for key in before.keyframes])
            self.assertEqual(self.session.cache_state, "invalid")

    def test_cancel_sample_edit_restores_authoritative_cache_preview(self) -> None:
        self.editor.begin_edit()
        working = self.session.working_pose
        assert working is not None
        raised = Pose(working.base_position + np.array([0.0, 0.0, 0.1]),
                      working.base_quaternion_wxyz, working.joint_positions)
        self.session.set_working_pose(raised)
        self.editor.commit_update()
        self.controller.regenerate()
        trajectory = self.session.trajectory
        assert trajectory is not None
        cached = trajectory.pose_at(0)
        self.controller.scrub_index(0)
        rendered: list[Pose] = []
        self.editor.render_pose = lambda pose, **_: rendered.append(pose)  # type: ignore[method-assign]
        self.controller.begin_edit_sample()
        self.editor.cancel_edit()
        self.assertTrue(rendered)
        np.testing.assert_allclose(rendered[-1].base_position, cached.base_position)
        np.testing.assert_allclose(rendered[-1].joint_positions, cached.joint_positions)

    def test_generation_disables_mutating_controls_until_real_cache_is_ready(self) -> None:
        original = app_module.generate_trajectory
        observed: list[tuple[bool, ...]] = []

        def inspect_busy(clip, robot):
            observed.append((self.controller.key.disabled, self.controller.retime_button.disabled,
                             self.controller.play_button.disabled, self.controller.scrub_button.disabled,
                             self.controller.save_button.disabled, self.controller.load_button.disabled,
                             self.controller.export_button.disabled))
            return original(clip, robot)

        with patch.object(app_module, "generate_trajectory", inspect_busy):
            self.controller.set_sample_rate(25.0)
            self.controller.regenerate()
        self.assertEqual(observed, [(True, True, True, True, True, True, True)])
        self.assertEqual(self.session.cache_state, "ready")


if __name__ == "__main__":
    unittest.main()
