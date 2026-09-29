"""Independent validation of editable JSON and dense NPZ contracts."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robot_animator.motion import DenseTrajectory, GroundPlane
from robot_animator.serialization import export_npz, load_clip, save_clip
from tests.fixtures import (
    CANONICAL_FOOT_NAMES,
    CANONICAL_JOINT_NAMES,
    JOINT_LIMITS,
    make_clip,
    make_keyframe,
    make_pose,
)


class SerializationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.robot = SimpleNamespace(
            joint_names=CANONICAL_JOINT_NAMES,
            foot_names=CANONICAL_FOOT_NAMES,
            joint_limits=JOINT_LIMITS.copy(),
        )

    def source_clip(self):
        return make_clip(
            sample_rate_hz=25.0,
            keyframes=(
                make_keyframe(identifier="stand", time=0.0, transition="linear", grounded=(True, False, True, False)),
                make_keyframe(identifier="lift", time=0.37, pose=make_pose(x=0.13, joint_delta=0.03), grounded=(True, False, False, True), transition="smoothstep"),
                make_keyframe(identifier="return", time=0.8, pose=make_pose(x=-0.04, joint_delta=-0.02), grounded=(True, True, True, True)),
            ),
        )

    def dense(self) -> DenseTrajectory:
        n = 3
        return DenseTrajectory(
            timestamps=np.array((0.0, 0.37, 0.8), dtype=np.float64),
            joint_positions=np.vstack((make_pose().joint_positions, make_pose(joint_delta=0.03).joint_positions, make_pose(joint_delta=-0.02).joint_positions)),
            base_positions=np.array(((0.0, 0.0, 0.32), (0.13, 0.0, 0.32), (-0.04, 0.0, 0.32)), dtype=np.float64),
            base_quaternions_wxyz=np.tile(np.array((1.0, 0.0, 0.0, 0.0)), (n, 1)),
            grounded=np.array(((True, True, True, True), (True, False, True, False), (True, True, True, True)), dtype=bool),
            foot_height_errors=np.array(((0.0, 0.0, 0.0, 0.0), (0.0, 0.02, -0.003, 0.0), (0.0, 0.0, 0.0, 0.0)), dtype=np.float64),
            contact_satisfied=np.array(((True, True, True, True), (True, False, False, True), (True, True, True, True)), dtype=bool),
            solver_success=np.array((True, False, True), dtype=bool),
            ground_plane=GroundPlane(np.array((0.0, 0.0, 1.0)), 0.0),
        )

    def test_json_roundtrip_preserves_source_values_and_does_not_mutate_clip(self) -> None:
        """Round-trip editable motion values without mutation so saving cannot change the source document."""
        clip = self.source_clip()
        before = copy.deepcopy(clip)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.json"
            save_clip(clip, path, self.robot)
            loaded = load_clip(path, self.robot)
        self.assertEqual(loaded.format_version, clip.format_version)
        self.assertEqual(loaded.robot_id, clip.robot_id)
        self.assertEqual(loaded.joint_names, clip.joint_names)
        self.assertEqual(loaded.foot_names, clip.foot_names)
        self.assertEqual(loaded.sample_rate_hz, clip.sample_rate_hz)
        self.assertEqual(loaded.ground_plane.offset, clip.ground_plane.offset)
        np.testing.assert_array_equal(loaded.ground_plane.normal, clip.ground_plane.normal)
        self.assertEqual([key.id for key in loaded.keyframes], ["stand", "lift", "return"])
        for actual, expected in zip(loaded.keyframes, clip.keyframes, strict=True):
            self.assertEqual(actual.time, expected.time)
            self.assertEqual(actual.transition, expected.transition)
            np.testing.assert_array_equal(actual.grounded, expected.grounded)
            np.testing.assert_array_equal(actual.pose.base_position, expected.pose.base_position)
            np.testing.assert_array_equal(actual.pose.base_quaternion_wxyz, expected.pose.base_quaternion_wxyz)
            np.testing.assert_array_equal(actual.pose.joint_positions, expected.pose.joint_positions)
        np.testing.assert_array_equal(clip.ground_plane.normal, before.ground_plane.normal)
        for actual, expected in zip(clip.keyframes, before.keyframes, strict=True):
            np.testing.assert_array_equal(actual.pose.joint_positions, expected.pose.joint_positions)

    def test_json_rejects_unsupported_or_malformed_values(self) -> None:
        """Reject incompatible or malformed source files before invalid poses reach editing or playback."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.json"
            save_clip(self.source_clip(), path, self.robot)
            valid = json.loads(path.read_text())
            cases = {
                "version": {**valid, "format_version": 2},
                "robot": {**valid, "robot_id": "other"},
                "joint_names": {**valid, "joint_names": list(CANONICAL_JOINT_NAMES[::-1])},
                "missing": {key: value for key, value in valid.items() if key != "keyframes"},
                "base_dimension": copy.deepcopy(valid),
                "nan": copy.deepcopy(valid),
                "quaternion": copy.deepcopy(valid),
                "joint_bounds": copy.deepcopy(valid),
                "grounded_type": copy.deepcopy(valid),
                "time_order": copy.deepcopy(valid),
            }
            cases["base_dimension"]["keyframes"][0]["pose"]["base_position"] = [0.0, 0.0]
            cases["nan"]["keyframes"][0]["pose"]["joint_positions"][0] = float("nan")
            cases["quaternion"]["keyframes"][0]["pose"]["base_quaternion_wxyz"] = [2.0, 0.0, 0.0, 0.0]
            cases["joint_bounds"]["keyframes"][0]["pose"]["joint_positions"][0] = 99.0
            cases["grounded_type"]["keyframes"][0]["grounded"][0] = 1
            cases["time_order"]["keyframes"][1]["time"] = 0.0
            for name, payload in cases.items():
                with self.subTest(case=name):
                    path.write_text(json.dumps(payload, allow_nan=True))
                    with self.assertRaisesRegex(ValueError, r".+"):
                        load_clip(path, self.robot)

    def test_npz_contains_explicit_named_arrays_and_exact_values_with_failed_samples(self) -> None:
        """Export named numeric motion and failure diagnostics so downstream readers need no pickle or hidden state."""
        trajectory = self.dense()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dense.npz"
            export_npz(trajectory, path)
            with np.load(path, allow_pickle=False) as data:
                expected_names = {"format_version", "robot_id", "joint_names", "foot_names", "timestamps", "joint_positions", "base_positions", "base_quaternions_wxyz", "grounded", "foot_height_errors", "contact_satisfied", "solver_success", "pinned", "pin_position_errors", "ground_plane_normal", "ground_plane_offset"}
                self.assertEqual(set(data.files), expected_names)
                self.assertEqual(int(data["format_version"]), 1)
                self.assertEqual(data["robot_id"].item(), "go2")
                self.assertEqual(data["joint_names"].dtype.kind, "U")
                self.assertEqual(data["foot_names"].dtype.kind, "U")
                for name in ("timestamps", "joint_positions", "base_positions", "base_quaternions_wxyz", "foot_height_errors"):
                    np.testing.assert_array_equal(data[name], getattr(trajectory, name))
                np.testing.assert_array_equal(data["pin_position_errors"], np.zeros((3, 4)))
                for name in ("grounded", "contact_satisfied", "solver_success"):
                    np.testing.assert_array_equal(data[name], getattr(trajectory, name))
                    self.assertEqual(data[name].dtype.kind, "b")
                np.testing.assert_array_equal(data["pinned"], np.zeros((3, 4), dtype=bool))
                self.assertEqual(data["pinned"].dtype.kind, "b")
                np.testing.assert_array_equal(data["ground_plane_normal"], trajectory.ground_plane.normal)
                self.assertEqual(float(data["ground_plane_offset"]), 0.0)

    def test_npz_rejects_malformed_dense_records(self) -> None:
        """Reject malformed dense motion before writing unusable or out-of-bounds playback data."""
        valid = self.dense()
        cases = {
            "timestamps_shape": dict(timestamps=np.array((0.0, 1.0))),
            "joint_shape": dict(joint_positions=np.zeros((3, 11))),
            "nan": dict(foot_height_errors=np.array(((0.0, 0.0, 0.0, np.nan),) * 3)),
            "complex": dict(joint_positions=np.asarray(valid.joint_positions, dtype=complex)),
            "quaternion": dict(base_quaternions_wxyz=np.tile(np.array((2.0, 0.0, 0.0, 0.0)), (3, 1))),
            "joint_bounds": dict(joint_positions=np.array(valid.joint_positions, copy=True)),
            "grounded": dict(grounded=np.zeros((3, 4), dtype=float)),
            "time_order": dict(timestamps=np.array((0.0, 0.8, 0.7))),
        }
        cases["complex"]["joint_positions"][0, 0] += 0.25j
        cases["joint_bounds"]["joint_positions"][0, 0] = JOINT_LIMITS[0, 1] + 0.01
        with tempfile.TemporaryDirectory() as directory:
            for name, changes in cases.items():
                with self.subTest(case=name):
                    values = {field: getattr(valid, field) for field in ("timestamps", "joint_positions", "base_positions", "base_quaternions_wxyz", "grounded", "foot_height_errors", "contact_satisfied", "solver_success")}
                    values.update(changes)
                    malformed = DenseTrajectory(**values, ground_plane=valid.ground_plane)
                    with self.assertRaisesRegex(ValueError, r".+"):
                        export_npz(malformed, Path(directory) / f"{name}.npz")


if __name__ == "__main__":
    unittest.main()
