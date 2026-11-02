"""Portable named reference-correction policy and playback contracts.

No simulator, neural-network runtime or transport dependencies belong here.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from go2_description import FOOT_NAMES, JOINT_NAMES, JOINT_LIMITS
from .reference import MotionReference

OBSERVATION_ADAPTER = "go2_reference_v1"
ACTION_ADAPTER = "go2_reference_correction_v1"
EXTENDED_ACTION_ADAPTER = "go2_reference_correction_v2"
ACTION_SCALES = {ACTION_ADAPTER: (.25,), EXTENDED_ACTION_ADAPTER: (.35, .4)}
STANDING_Q = (-.1, .9, -1.8, .1, .9, -1.8) * 2
KP = (20., 20., 40.) * 4
KD = (1., 1., 2.) * 4
EFFORT_LIMITS = (23.5, 23.5, 45.) * 4


@dataclass(frozen=True)
class ReferencePlaybackSample:
    phase: float
    source_time: float
    active: bool


@dataclass(frozen=True)
class ReferencePlaybackCfg:
    source_duration: float
    time_scale: float = 1.
    entry_hold_s: float = .5
    exit_hold_s: float = .75
    cycle_count: int = 1
    cycle_hold_s: float = 0.
    loop_start_s: float | None = None
    loop_end_s: float | None = None

    def __post_init__(self):
        for name in ("source_duration", "time_scale", "entry_hold_s", "exit_hold_s", "cycle_hold_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0 or (name in ("source_duration", "time_scale") and value == 0):
                raise ValueError(f"{name} has an invalid duration/scale")
        if type(self.cycle_count) is not int or self.cycle_count < 1:
            raise ValueError("cycle_count must be a positive integer")
        if (self.loop_start_s is None) != (self.loop_end_s is None):
            raise ValueError("loop_start_s and loop_end_s must be supplied together")
        if self.loop_start_s is not None:
            values = (self.loop_start_s, self.loop_end_s)
            if (any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in values)
                    or not 0. <= self.loop_start_s < self.loop_end_s <= self.source_duration):
                raise ValueError("loop window must lie within the reference duration")
        try:
            finite = math.isfinite(self.episode_duration_s)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("playback duration must be finite")

    @property
    def cycle_duration_s(self) -> float:
        duration = self.source_duration if self.loop_start_s is None else self.loop_end_s - self.loop_start_s
        return duration * self.time_scale + self.cycle_hold_s

    @property
    def intro_duration_s(self) -> float:
        return 0. if self.loop_start_s is None else self.loop_start_s * self.time_scale

    @property
    def outro_duration_s(self) -> float:
        return 0. if self.loop_end_s is None else (self.source_duration - self.loop_end_s) * self.time_scale

    @property
    def motion_duration_s(self) -> float:
        return self.intro_duration_s + self.cycle_count * self.cycle_duration_s + self.outro_duration_s

    def cycle_window(self, index: int) -> tuple[float, float]:
        if type(index) is not int or not 0 <= index < self.cycle_count:
            raise ValueError("cycle index is outside the playback schedule")
        start = self.entry_hold_s + self.intro_duration_s + index * self.cycle_duration_s
        return start, start + self.cycle_duration_s

    @property
    def episode_duration_s(self) -> float:
        return self.entry_hold_s + self.motion_duration_s + self.exit_hold_s

    def sample(self, elapsed: float) -> ReferencePlaybackSample:
        if not math.isfinite(elapsed):
            raise ValueError("elapsed must be finite")
        t = max(0., float(elapsed)) - self.entry_hold_s
        if t < 0.:
            return ReferencePlaybackSample(0., 0., False)
        if t >= self.motion_duration_s - 1e-10:
            return ReferencePlaybackSample(1., self.source_duration, False)
        if self.loop_start_s is not None:
            if t < self.intro_duration_s - 1e-10:
                return ReferencePlaybackSample(0., t / self.time_scale, True)
            loop_elapsed = max(0., t - self.intro_duration_s)
            repeated_duration = self.cycle_count * self.cycle_duration_s
            if loop_elapsed >= repeated_duration - 1e-10:
                source_time = self.loop_end_s + max(0., loop_elapsed - repeated_duration) / self.time_scale
                return ReferencePlaybackSample(1., min(source_time, self.source_duration), True)
            local = loop_elapsed % self.cycle_duration_s
            if math.isclose(local, self.cycle_duration_s, abs_tol=1e-10, rel_tol=0.):
                local = 0.
            source_time = min(self.loop_end_s, self.loop_start_s + local / self.time_scale)
            # The loop pause holds the shifted pose, never neutral standing.
            return ReferencePlaybackSample(local / self.cycle_duration_s, source_time, True)
        local = t % self.cycle_duration_s
        # Decimal policy ticks must land on the same boundary across consumers.
        if math.isclose(local, self.cycle_duration_s, abs_tol=1e-10, rel_tol=0.):
            local = 0.
        source_time = min(self.source_duration, local / self.time_scale)
        active = local < self.source_duration * self.time_scale - 1e-10
        return ReferencePlaybackSample(local / self.cycle_duration_s, source_time, active)


@dataclass(frozen=True)
class ReferencePolicyMetadata:
    action_name: str
    playback_mode: str
    timing: ReferencePlaybackCfg
    action_scale: float
    source_sha256: str
    policy_dt: float = .02
    standing_q: tuple[float, ...] = STANDING_Q
    joint_limits: tuple[tuple[float, float], ...] = JOINT_LIMITS
    kp: tuple[float, ...] = KP
    kd: tuple[float, ...] = KD
    effort_limits: tuple[float, ...] = EFFORT_LIMITS

    @property
    def episode_duration_s(self) -> float:
        return self.timing.episode_duration_s


def _exact_array(meta: dict[str, Any], name: str, expected) -> None:
    try:
        actual = np.asarray(meta.get(name), dtype=float)
        target = np.asarray(expected, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid {name}") from error
    if actual.shape != target.shape or not np.isfinite(actual).all() or not np.allclose(actual, target, rtol=0., atol=1e-6):
        raise ValueError(f"unsupported reference policy {name}")


def validate_reference_policy_metadata(meta: dict[str, Any], reference_path: str | Path,
                                       provenance: dict[str, Any], *,
                                       action_adapter: str = ACTION_ADAPTER) -> ReferencePolicyMetadata:
    """Validate the supported Go2 ABI, exact reference identity and playback clock.

    Correction range is bounded by the adapter and explicitly recorded in metadata. Both versions
    preserve observation order, joint order, PD gains and physical joint limits.
    """
    if action_adapter not in ACTION_SCALES:
        raise ValueError("unsupported reference action adapter")
    if not isinstance(meta, dict) or not isinstance(provenance, dict):
        raise ValueError("reference policy metadata/provenance must be objects")
    action_scale = meta.get("action_scale")
    if (isinstance(action_scale, bool) or not isinstance(action_scale, (int, float))
            or action_scale not in ACTION_SCALES[action_adapter]):
        raise ValueError("unsupported reference policy action_scale")
    for key, expected in (("format_version", 1), ("obs_dim", 56), ("action_dim", 12),
                          ("observation_normalization", "none")):
        if meta.get(key) != expected:
            raise ValueError(f"invalid reference policy {key}")
    name = meta.get("action_name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name):
        raise ValueError("invalid action_name")
    mode = meta.get("playback_mode")
    if mode not in ("once", "cyclic"):
        raise ValueError("playback_mode must be once or cyclic")
    for key, expected in (("joint_names", JOINT_NAMES), ("foot_names", FOOT_NAMES)):
        if not isinstance(meta.get(key), (list, tuple)) or tuple(meta[key]) != expected:
            raise ValueError(f"reference policy {key} must preserve canonical order")
    for key, expected in (("standing_q", STANDING_Q), ("joint_limits", JOINT_LIMITS),
                          ("kp", KP), ("kd", KD), ("effort_limits", EFFORT_LIMITS),
                          ("action_scale", action_scale), ("policy_dt", .02)):
        _exact_array(meta, key, expected)
    try:
        timing = ReferencePlaybackCfg(**{key: meta[key] for key in
            ("source_duration", "time_scale", "entry_hold_s", "exit_hold_s")},
            cycle_count=meta.get("cycle_count", 1), cycle_hold_s=meta.get("cycle_hold_s", 0.),
            loop_start_s=meta.get("loop_start_s"), loop_end_s=meta.get("loop_end_s"))
    except (KeyError, TypeError) as error:
        raise ValueError("reference policy has invalid playback timing") from error
    if mode == "once" and (timing.cycle_count != 1 or timing.cycle_hold_s != 0.):
        raise ValueError("once playback requires one source cycle without a cycle pause")
    path = Path(reference_path)
    if path.suffix.lower() != ".npz":
        raise ValueError("reference policy requires an authoritative NPZ")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if meta.get("source_sha256") != digest or provenance.get("source_sha256") != digest:
        raise ValueError("reference policy source hash mismatch")
    reference = MotionReference.load(path)
    if not math.isclose(reference.duration, timing.source_duration, abs_tol=1e-8, rel_tol=0.):
        raise ValueError("reference duration does not match policy timing")
    if reference.timestamps[0] != 0.:
        raise ValueError("reference must start at source time zero")
    endpoints = reference.sample(np.array([0., reference.duration]))["joint_positions"]
    if not np.allclose(endpoints, STANDING_Q, atol=1e-3, rtol=0.):
        raise ValueError("reference must enter and return through the supported standing pose")
    validate_loop_reference(reference, timing)
    return ReferencePolicyMetadata(name, mode, timing, action_scale, digest)


def validate_loop_reference(reference: MotionReference, timing: ReferencePlaybackCfg) -> None:
    """Reject a loop seam that would jump pose or resume with a raised support."""
    if timing.loop_start_s is None:
        return
    seam = reference.sample(np.array([timing.loop_start_s, timing.loop_end_s]))
    for field in ("joint_positions", "base_positions"):
        if not np.allclose(seam[field][0], seam[field][1], atol=1e-4, rtol=0.):
            raise ValueError(f"loop endpoints must agree in {field}")
    if abs(float(np.dot(*seam["base_quaternions_wxyz"]))) < 1. - 1e-6:
        raise ValueError("loop endpoints must agree in orientation")
    if not seam["grounded"].all() or np.max(np.abs(seam["foot_height_errors"])) > .001:
        raise ValueError("loop endpoints must have all feet grounded")
