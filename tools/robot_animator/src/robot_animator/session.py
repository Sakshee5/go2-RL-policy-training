"""Viewer-independent sparse-clip editing state.

The session owns authoring state and cache validity, but never solves or
generates motion.  Callers hand a ready ``DenseTrajectory`` back through
``set_generated`` after their synchronous generation step.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Literal, Mapping

import numpy as np
from numpy.typing import ArrayLike

from .motion import (
    CANONICAL_FOOT_NAMES,
    CANONICAL_JOINT_NAMES,
    Clip,
    DenseTrajectory,
    Keyframe,
    Pose,
    Transition,
    validate_clip,
    validate_pin_targets,
    validate_pose,
)
from .robot import Go2Robot


CacheState = Literal["invalid", "generating", "ready", "failed"]
EditOrigin = Literal["key", "sample"]


def _copy_pose(pose: Pose) -> Pose:
    return Pose(
        np.asarray(pose.base_position, dtype=float).copy(),
        np.asarray(pose.base_quaternion_wxyz, dtype=float).copy(),
        np.asarray(pose.joint_positions, dtype=float).copy(),
    )


def _grounded(value: ArrayLike) -> np.ndarray:
    result = np.asarray(value)
    if result.shape != (4,) or not all(isinstance(item, (bool, np.bool_)) for item in result):
        raise ValueError("grounded must contain four booleans in FL, FR, RL, RR order")
    return result.astype(bool, copy=True)


def _copy_pin_targets(value: Mapping[str, ArrayLike]) -> dict[str, np.ndarray]:
    """Validate and deep-copy persisted key-time anchors."""
    validate_pin_targets(value)
    return {name: np.asarray(target, dtype=float).copy() for name, target in value.items()}


def _finite_time(value: float, name: str = "time") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    value = float(value)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def initial_clip(robot: Go2Robot) -> Clip:
    """Create the one-key, four-foot standing clip required for a new session."""
    if not isinstance(robot, Go2Robot):
        raise ValueError("robot must be a Go2Robot")
    clip = Clip(
        format_version=1,
        robot_id="go2",
        joint_names=CANONICAL_JOINT_NAMES,
        foot_names=CANONICAL_FOOT_NAMES,
        ground_plane=deepcopy(robot.fixed_ground_plane),
        sample_rate_hz=50.0,
        keyframes=(Keyframe("key-000", 0.0, _copy_pose(robot.standing_pose()), np.ones(4, dtype=bool)),),
    )
    validate_clip(clip, robot.joint_limits)
    return deepcopy(clip)


class EditorSession:
    """Small synchronous editor state machine for one validated Go2 clip."""

    def __init__(self, clip: Clip, robot: Go2Robot) -> None:
        if not isinstance(robot, Go2Robot):
            raise ValueError("robot must be a Go2Robot")
        validate_clip(clip, robot.joint_limits)
        self.robot = robot
        self._clip = deepcopy(clip)
        self._selected_key_id: str | None = self._clip.keyframes[0].id
        self._working_pose: Pose | None = None
        self._working_grounded: np.ndarray | None = None
        self._working_pin_targets: dict[str, np.ndarray] | None = None
        self._edit_origin: EditOrigin | None = None
        self._edit_key_id: str | None = None
        self._undo: list[Clip] = []
        self._redo: list[Clip] = []
        self._cache_state: CacheState = "invalid"
        self._trajectory: DenseTrajectory | None = None
        self._cache_error: str | None = None
        self._revision = 0
        self._playhead_index: int | None = None
        self._playhead_time = 0.0

    @property
    def clip(self) -> Clip:
        return deepcopy(self._clip)

    @property
    def selected_key_id(self) -> str | None:
        return self._selected_key_id

    @property
    def working_pose(self) -> Pose | None:
        return None if self._working_pose is None else _copy_pose(self._working_pose)

    @property
    def working_grounded(self) -> np.ndarray | None:
        return None if self._working_grounded is None else self._working_grounded.copy()

    @property
    def working_pin_targets(self) -> dict[str, np.ndarray] | None:
        return None if self._working_pin_targets is None else _copy_pin_targets(self._working_pin_targets)

    @property
    def edit_origin(self) -> EditOrigin | None:
        return self._edit_origin

    @property
    def cache_state(self) -> CacheState:
        return self._cache_state

    @property
    def cache_error(self) -> str | None:
        return self._cache_error

    @property
    def trajectory(self) -> DenseTrajectory | None:
        return None if self._cache_state != "ready" or self._trajectory is None else deepcopy(self._trajectory)

    @property
    def playhead_index(self) -> int | None:
        return self._playhead_index

    @property
    def playhead_time(self) -> float:
        return self._playhead_time

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def _require_not_editing(self) -> None:
        if self._edit_origin is not None:
            raise RuntimeError("commit or cancel the active edit before navigating or changing the clip")

    def _key_index(self, key_id: str) -> int:
        for index, keyframe in enumerate(self._clip.keyframes):
            if keyframe.id == key_id:
                return index
        raise ValueError(f"unknown keyframe ID {key_id!r}")

    def _new_id(self) -> str:
        occupied = {keyframe.id for keyframe in self._clip.keyframes}
        index = 0
        while f"key-{index:03d}" in occupied:
            index += 1
        return f"key-{index:03d}"

    def _set_clip(self, clip: Clip, *, undoable: bool) -> None:
        validate_clip(clip, self.robot.joint_limits)
        if undoable:
            self._undo.append(deepcopy(self._clip))
            self._redo.clear()
        self._clip = deepcopy(clip)
        self._invalidate_cache()
        self._resolve_selection()

    def _resolve_selection(self) -> None:
        ids = {keyframe.id for keyframe in self._clip.keyframes}
        if self._selected_key_id not in ids:
            self._selected_key_id = self._clip.keyframes[0].id
        if self._playhead_index is not None:
            self._playhead_index = None
        if self._selected_key_id is not None:
            self._playhead_time = self._clip.keyframes[self._key_index(self._selected_key_id)].time

    def _invalidate_cache(self) -> None:
        self._revision += 1
        self._cache_state = "invalid"
        self._trajectory = None
        self._cache_error = None

    def _clear_edit(self) -> None:
        self._working_pose = None
        self._working_grounded = None
        self._working_pin_targets = None
        self._edit_origin = None
        self._edit_key_id = None

    def select_key(self, key_id: str) -> None:
        self._require_not_editing()
        self._key_index(key_id)
        self._selected_key_id = key_id
        self._playhead_index = None
        self._playhead_time = self._clip.keyframes[self._key_index(key_id)].time

    def begin_edit_key(self, key_id: str | None = None) -> None:
        self._require_not_editing()
        selected = self._selected_key_id if key_id is None else key_id
        if selected is None:
            raise ValueError("select a keyframe before editing it")
        keyframe = self._clip.keyframes[self._key_index(selected)]
        self._selected_key_id = selected
        self._working_pose = _copy_pose(keyframe.pose)
        self._working_grounded = _grounded(keyframe.grounded)
        self._working_pin_targets = _copy_pin_targets(keyframe.pin_targets)
        self._edit_origin = "key"
        self._edit_key_id = selected

    def begin_edit_sample(self, index: int | None = None) -> None:
        self._require_not_editing()
        if self._cache_state != "ready" or self._trajectory is None:
            raise RuntimeError("a ready trajectory is required to edit a scrubbed sample")
        chosen = self._playhead_index if index is None else index
        if chosen is None:
            raise ValueError("provide a sample index or scrub a ready trajectory first")
        self.scrub(chosen)
        assert self._trajectory is not None and self._playhead_index is not None
        chosen = self._playhead_index
        self._working_pose = _copy_pose(self._trajectory.pose_at(chosen))
        self._working_grounded = _grounded(np.asarray(self._trajectory.grounded)[chosen])
        self._working_pin_targets = {}
        self._edit_origin = "sample"
        self._edit_key_id = None

    def set_working_pose(self, pose: Pose) -> None:
        if self._edit_origin is None:
            raise RuntimeError("begin an edit before changing the working pose")
        validate_pose(pose, self.robot.joint_limits)
        self._working_pose = _copy_pose(pose)

    def set_working_grounded(self, grounded: ArrayLike) -> None:
        if self._edit_origin is None:
            raise RuntimeError("begin an edit before changing grounded intent")
        self._working_grounded = _grounded(grounded)

    def set_working_pin_targets(self, pin_targets: Mapping[str, ArrayLike]) -> None:
        if self._edit_origin is None:
            raise RuntimeError("begin an edit before changing pin targets")
        self._working_pin_targets = _copy_pin_targets(pin_targets)

    def _working_key(self, key_id: str, time: float, transition: Transition = "smoothstep") -> Keyframe:
        if self._working_pose is None or self._working_grounded is None or self._working_pin_targets is None:
            raise RuntimeError("active edit has no working pose/contact buffer")
        return Keyframe(key_id, time, _copy_pose(self._working_pose), self._working_grounded.copy(), transition, _copy_pin_targets(self._working_pin_targets))

    def commit_add(self, time: float) -> str:
        if self._edit_origin is None:
            raise RuntimeError("begin an edit before adding a keyframe")
        timestamp = _finite_time(time)
        if any(keyframe.time == timestamp for keyframe in self._clip.keyframes):
            raise ValueError(f"a keyframe already exists at {timestamp}")
        key_id = self._new_id()
        keyframes = list(self._clip.keyframes)
        keyframes.append(self._working_key(key_id, timestamp))
        keyframes.sort(key=lambda keyframe: keyframe.time)
        self._set_clip(replace(self._clip, keyframes=tuple(keyframes)), undoable=True)
        self._selected_key_id = key_id
        self._playhead_time = timestamp
        self._clear_edit()
        return key_id

    def commit_update(self) -> None:
        if self._edit_origin != "key" or self._edit_key_id is None:
            raise RuntimeError("commit_update requires an edit started from a selected key")
        index = self._key_index(self._edit_key_id)
        original = self._clip.keyframes[index]
        keyframes = list(self._clip.keyframes)
        keyframes[index] = self._working_key(original.id, original.time, original.transition)
        self._set_clip(replace(self._clip, keyframes=tuple(keyframes)), undoable=True)
        self._selected_key_id = original.id
        self._playhead_time = original.time
        self._clear_edit()

    def cancel_edit(self) -> None:
        if self._edit_origin is None:
            raise RuntimeError("there is no active edit to cancel")
        self._clear_edit()

    def delete_key(self, key_id: str) -> None:
        self._require_not_editing()
        index = self._key_index(key_id)
        if index == 0:
            raise ValueError("the initial keyframe at time zero is protected")
        keyframes = list(self._clip.keyframes)
        del keyframes[index]
        self._set_clip(replace(self._clip, keyframes=tuple(keyframes)), undoable=True)

    def duplicate_key(self, key_id: str, time: float, new_id: str | None = None) -> str:
        self._require_not_editing()
        source = self._clip.keyframes[self._key_index(key_id)]
        timestamp = _finite_time(time)
        if any(keyframe.time == timestamp for keyframe in self._clip.keyframes):
            raise ValueError(f"a keyframe already exists at {timestamp}")
        result_id = self._new_id() if new_id is None else new_id
        if not isinstance(result_id, str) or not result_id or any(keyframe.id == result_id for keyframe in self._clip.keyframes):
            raise ValueError("new_id must be a nonempty unused keyframe ID")
        copied = Keyframe(result_id, timestamp, _copy_pose(source.pose), _grounded(source.grounded), source.transition, _copy_pin_targets(source.pin_targets))
        keyframes = sorted((*self._clip.keyframes, copied), key=lambda keyframe: keyframe.time)
        self._set_clip(replace(self._clip, keyframes=tuple(keyframes)), undoable=True)
        self._selected_key_id = result_id
        self._playhead_time = timestamp
        return result_id

    def retime_key(self, key_id: str, time: float) -> None:
        self._require_not_editing()
        index = self._key_index(key_id)
        timestamp = _finite_time(time)
        if index == 0 and timestamp != 0.0:
            raise ValueError("the initial keyframe must remain at time zero")
        if index != 0 and timestamp == 0.0:
            raise ValueError("only the protected initial keyframe may use time zero")
        if any(keyframe.id != key_id and keyframe.time == timestamp for keyframe in self._clip.keyframes):
            raise ValueError(f"a keyframe already exists at {timestamp}")
        keyframes = list(self._clip.keyframes)
        keyframes[index] = replace(keyframes[index], time=timestamp)
        keyframes.sort(key=lambda keyframe: keyframe.time)
        self._set_clip(replace(self._clip, keyframes=tuple(keyframes)), undoable=True)
        self._selected_key_id = key_id
        self._playhead_time = timestamp

    def set_transition(self, key_id: str, transition: Transition) -> None:
        self._require_not_editing()
        if transition not in ("linear", "smoothstep"):
            raise ValueError("transition must be 'linear' or 'smoothstep'")
        index = self._key_index(key_id)
        keyframes = list(self._clip.keyframes)
        keyframes[index] = replace(keyframes[index], transition=transition)
        self._set_clip(replace(self._clip, keyframes=tuple(keyframes)), undoable=True)

    def set_sample_rate_hz(self, sample_rate_hz: float) -> None:
        self._require_not_editing()
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, (int, float, np.integer, np.floating)) or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive and finite")
        self._set_clip(replace(self._clip, sample_rate_hz=float(sample_rate_hz)), undoable=True)

    def suggest_duplicate_time(self, key_id: str) -> float:
        """Return the next free sample-grid time after a source key."""
        source = self._clip.keyframes[self._key_index(key_id)]
        step = 1.0 / float(self._clip.sample_rate_hz)
        suggestion = float(source.time) + step
        if not np.isfinite(suggestion) or suggestion <= source.time:
            raise ValueError("sample rate cannot advance this keyframe time")
        occupied = [float(keyframe.time) for keyframe in self._clip.keyframes]
        while any(np.isclose(suggestion, time, rtol=0.0, atol=1e-12) for time in occupied):
            advanced = suggestion + step
            if not np.isfinite(advanced) or advanced <= suggestion:
                raise ValueError("sample rate cannot produce another representable duplicate time")
            suggestion = advanced
        return suggestion

    def rename_key(self, key_id: str, new_id: str) -> None:
        """Rename a source key without invalidating its numerical cache."""
        self._require_not_editing()
        index = self._key_index(key_id)
        if not isinstance(new_id, str) or not new_id.strip():
            raise ValueError("new_id must be a nonblank keyframe ID")
        if new_id != key_id and any(keyframe.id == new_id for keyframe in self._clip.keyframes):
            raise ValueError("new_id must be unused")
        if new_id == key_id:
            return
        keyframes = list(self._clip.keyframes)
        keyframes[index] = replace(keyframes[index], id=new_id)
        updated = replace(self._clip, keyframes=tuple(keyframes))
        validate_clip(updated, self.robot.joint_limits)
        self._undo.append(deepcopy(self._clip))
        self._redo.clear()
        self._clip = deepcopy(updated)
        if self._selected_key_id == key_id:
            self._selected_key_id = new_id

    @staticmethod
    def _names_only_change(before: Clip, after: Clip) -> bool:
        """Whether two clip revisions differ solely in corresponding key IDs."""
        if (
            before.format_version != after.format_version or before.robot_id != after.robot_id
            or before.joint_names != after.joint_names or before.foot_names != after.foot_names
            or before.sample_rate_hz != after.sample_rate_hz
            or not np.array_equal(before.ground_plane.normal, after.ground_plane.normal)
            or before.ground_plane.offset != after.ground_plane.offset
            or len(before.keyframes) != len(after.keyframes)
        ):
            return False
        for old, new in zip(before.keyframes, after.keyframes):
            if (
                old.time != new.time or old.transition != new.transition
                or not np.array_equal(old.grounded, new.grounded)
                or not np.array_equal(old.pose.base_position, new.pose.base_position)
                or not np.array_equal(old.pose.base_quaternion_wxyz, new.pose.base_quaternion_wxyz)
                or not np.array_equal(old.pose.joint_positions, new.pose.joint_positions)
                or set(old.pin_targets) != set(new.pin_targets)
                or any(not np.array_equal(old.pin_targets[name], new.pin_targets[name]) for name in old.pin_targets)
            ):
                return False
        return True

    def _map_selection_by_index(self, before: Clip, after: Clip) -> None:
        if self._selected_key_id is None:
            return
        for index, keyframe in enumerate(before.keyframes):
            if keyframe.id == self._selected_key_id:
                self._selected_key_id = after.keyframes[index].id
                return
        self._resolve_selection()

    def undo(self) -> None:
        self._require_not_editing()
        if not self._undo:
            raise RuntimeError("nothing to undo")
        previous = self._undo.pop()
        current = self._clip
        self._redo.append(deepcopy(current))
        self._clip = previous
        if self._names_only_change(current, previous):
            self._map_selection_by_index(current, previous)
        else:
            self._invalidate_cache()
            self._resolve_selection()

    def redo(self) -> None:
        self._require_not_editing()
        if not self._redo:
            raise RuntimeError("nothing to redo")
        following = self._redo.pop()
        current = self._clip
        self._undo.append(deepcopy(current))
        self._clip = following
        if self._names_only_change(current, following):
            self._map_selection_by_index(current, following)
        else:
            self._invalidate_cache()
            self._resolve_selection()

    def begin_generation(self) -> int:
        self._require_not_editing()
        self._cache_state = "generating"
        self._trajectory = None
        self._cache_error = None
        return self._revision

    def set_generated(self, trajectory: DenseTrajectory, revision: int) -> None:
        self._require_not_editing()
        if revision != self._revision:
            raise RuntimeError("generated trajectory belongs to an outdated clip revision")
        if not isinstance(trajectory, DenseTrajectory):
            raise ValueError("trajectory must be a DenseTrajectory")
        timestamps = np.asarray(trajectory.timestamps, dtype=float)
        if timestamps.ndim != 1 or not len(timestamps) or not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) < 0):
            raise ValueError("trajectory timestamps must be finite and sorted")
        self._trajectory = deepcopy(trajectory)
        self._cache_state = "ready"
        self._cache_error = None

    def set_generation_failed(self, message: str, revision: int) -> None:
        self._require_not_editing()
        if revision != self._revision:
            raise RuntimeError("generation failure belongs to an outdated clip revision")
        if not isinstance(message, str) or not message:
            raise ValueError("generation failure message must be nonempty")
        self._trajectory = None
        self._cache_state = "failed"
        self._cache_error = message

    def cached_pose_at(self, index: int) -> Pose:
        if self._cache_state != "ready" or self._trajectory is None:
            raise RuntimeError("no ready trajectory is available")
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= int(index) < len(np.asarray(self._trajectory.timestamps)):
            raise IndexError("trajectory sample index is out of range")
        return _copy_pose(self._trajectory.pose_at(int(index)))

    def scrub(self, index: int) -> None:
        self._require_not_editing()
        self.cached_pose_at(index)
        assert self._trajectory is not None
        self._playhead_index = int(index)
        self._playhead_time = float(np.asarray(self._trajectory.timestamps)[int(index)])
        self._selected_key_id = None

    def replace_clip(self, clip: Clip) -> None:
        self._require_not_editing()
        validate_clip(clip, self.robot.joint_limits)
        self._clip = deepcopy(clip)
        self._undo.clear()
        self._redo.clear()
        self._selected_key_id = self._clip.keyframes[0].id
        self._playhead_index = None
        self._playhead_time = 0.0
        self._invalidate_cache()
