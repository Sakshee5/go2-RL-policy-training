"""Independent integrity check for the committed territory-marking demo."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from robot_animator.robot import load_go2
from robot_animator.serialization import load_clip
from robot_animator.settings import Settings
from robot_animator.trajectory import generate_trajectory


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "territory_marking.json"


class TerritoryMarkingDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.robot = load_go2()

    def test_demo_is_a_reproducible_headless_territory_marking_reference(self) -> None:
        """Export the shipped marking example through the CLI so colleagues can reproduce a bounded, contact-valid motion."""
        clip = load_clip(DEMO, self.robot)
        self.assertEqual(len(clip.keyframes), 5)
        times = np.asarray([key.time for key in clip.keyframes], dtype=float)
        self.assertEqual(times[0], 0.0)
        self.assertTrue(np.all(np.isfinite(times)))
        self.assertTrue(np.all(np.diff(times) > 0.0))
        self.assertTrue(np.all(clip.keyframes[0].grounded))
        self.assertFalse(clip.keyframes[2].grounded[2])  # RL is deliberately free while lifted.
        self.assertGreater(clip.keyframes[3].time - clip.keyframes[2].time, 0.0)
        for name in ("base_position", "base_quaternion_wxyz", "joint_positions"):
            np.testing.assert_allclose(getattr(clip.keyframes[2].pose, name), getattr(clip.keyframes[3].pose, name), atol=0.0)
            np.testing.assert_allclose(getattr(clip.keyframes[0].pose, name), getattr(clip.keyframes[-1].pose, name), atol=0.0)
        feet = self.robot.foot_centers(clip.keyframes[2].pose)
        standing_feet = self.robot.foot_centers(clip.keyframes[0].pose)
        self.assertGreater(feet[2, 2] - standing_feet[2, 2], 0.05)

        first = generate_trajectory(clip, self.robot)
        second = generate_trajectory(clip, self.robot)
        for name in ("timestamps", "joint_positions", "base_positions", "base_quaternions_wxyz", "grounded",
                     "foot_height_errors", "contact_satisfied", "solver_success"):
            np.testing.assert_allclose(np.asarray(getattr(first, name)), np.asarray(getattr(second, name)), atol=1e-10, rtol=0.0)
        self.assertTrue(np.all(first.joint_positions >= self.robot.joint_limits[:, 0]))
        self.assertTrue(np.all(first.joint_positions <= self.robot.joint_limits[:, 1]))
        active = np.asarray(first.grounded, dtype=bool)
        self.assertTrue(np.all(np.abs(np.asarray(first.foot_height_errors)[active]) <= Settings().contact_tolerance_m))
        self.assertTrue(np.all(first.contact_satisfied[active]))
        self.assertTrue(np.all(first.solver_success))

        with tempfile.TemporaryDirectory() as directory:
            exported = Path(directory) / "demo.npz"
            completed = subprocess.run([sys.executable, "-m", "robot_animator.headless", str(DEMO), str(exported)],
                                       capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with np.load(exported, allow_pickle=False) as output:
                np.testing.assert_allclose(output["timestamps"], first.timestamps, atol=1e-10, rtol=0.0)
                np.testing.assert_allclose(output["joint_positions"], first.joint_positions, atol=1e-10, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
