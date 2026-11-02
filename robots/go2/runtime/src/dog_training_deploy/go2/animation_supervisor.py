"""Pure timing and safety gate for Go2 reference actions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class AnimationState(str, Enum):
    WALK = "WALK"
    RAMP_TO_ZERO = "RAMP_TO_ZERO"
    SETTLE = "SETTLE"
    ANIMATE = "ANIMATE"
    RETURN = "RETURN"


@dataclass(frozen=True, slots=True)
class StateHealth:
    """LowState values needed for the settle gate, independent of DDS types."""

    tick: int
    age_s: float
    quaternion_wxyz: tuple[float, float, float, float]
    joint_positions: tuple[float, ...]
    joint_velocities: tuple[float, ...]
    gyro: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class SupervisorOutput:
    state: AnimationState
    command_scale: float
    animation_elapsed_s: float | None
    animation_blend: float
    epoch: int
    reset_walking_runtime: bool = False
    reset_animation_runtime: bool = False


class AnimationSupervisor:
    """Enforce WALK → ramp → settle → configured action → return → WALK.

    Call ``event`` for timestamped keyboard events and ``step`` once per control
    cycle. The caller must discard queued terminal events when ``epoch`` changes.
    """

    RAMP_S = 0.50
    SETTLE_DWELL_S = 0.30
    SETTLE_TIMEOUT_S = 3.0
    ANIMATION_S = 7.70
    ENTRY_BLEND_S = 0.30
    RETURN_BLEND_S = 0.30
    MAX_STATE_AGE_S = 0.10

    def __init__(
        self, standing_q: tuple[float, ...], *, animation_duration_s: float = ANIMATION_S,
        cyclic: bool = False, cycles: int = 1, entry_hold_s: float = 0.0,
        exit_hold_s: float = 0.0,
    ) -> None:
        if len(standing_q) != 12:
            raise ValueError("standing_q must contain 12 joints")
        if (not all(math.isfinite(value) for value in (animation_duration_s, entry_hold_s, exit_hold_s))
                or animation_duration_s <= 0 or entry_hold_s < 0 or exit_hold_s < 0):
            raise ValueError("animation timing must be finite and positive, with nonnegative holds")
        if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
            raise ValueError("cycles must be a positive integer")
        if not cyclic and cycles != 1:
            raise ValueError("repetition requires a cyclic action bundle")
        self.cyclic = cyclic
        self.cycle_duration_s = animation_duration_s
        self.entry_hold_s = entry_hold_s
        self.exit_hold_s = exit_hold_s
        self.animation_duration_s = entry_hold_s + cycles * animation_duration_s + exit_hold_s
        self._stop_at_s: float | None = None
        self.standing_q = tuple(float(x) for x in standing_q)
        self.state = AnimationState.WALK
        self.epoch = 0
        self._entered_at = 0.0
        self._settle_good_since: float | None = None
        self._settle_last_tick: int | None = None
        self._animate_started_at: float | None = None
        self._last_terminal_at: dict[str, float] = {"b": -math.inf, "m": -math.inf}

    def reset(self, now_s: float) -> None:
        """Cancel playback and invalidate queued events after a stream interruption."""
        self._transition(AnimationState.WALK, now_s)
        self._animate_started_at = None
        self._stop_at_s = None
        self._last_terminal_at = {"b": -math.inf, "m": -math.inf}

    def event(self, key: str, timestamp_s: float, epoch: int) -> bool:
        """Accept an event only in its originating WALK epoch.

        ``z`` cancels an accepted request before playback. Repeated B/M terminal
        bytes are ignored until 0.30 seconds of silence for that key.
        """
        key = key.lower()
        if key not in {"b", "m", "z"} or not math.isfinite(timestamp_s):
            return False
        if key in self._last_terminal_at:
            previous = self._last_terminal_at[key]
            self._last_terminal_at[key] = timestamp_s
            if timestamp_s - previous < 0.30:
                return False
        if epoch != self.epoch or timestamp_s < self._entered_at:
            return False
        if self.state is AnimationState.ANIMATE and self.cyclic and key in {"z", "b"}:
            assert self._animate_started_at is not None
            elapsed = max(0.0, timestamp_s - self._animate_started_at - self.entry_hold_s)
            boundary = (math.floor(elapsed / self.cycle_duration_s) + 1) * self.cycle_duration_s
            self._stop_at_s = min(
                self._stop_at_s if self._stop_at_s is not None else self.animation_duration_s,
                self.entry_hold_s + boundary + self.exit_hold_s,
            )
            return True
        if key == "z":
            if self.state in {AnimationState.RAMP_TO_ZERO, AnimationState.SETTLE}:
                self._transition(AnimationState.WALK, timestamp_s)
                return True
            return False
        if self.state is not AnimationState.WALK:
            return False
        self._transition(AnimationState.RAMP_TO_ZERO, timestamp_s)
        self._ramp_marks = key == "m"
        return True

    def step(self, now_s: float, health: StateHealth | None) -> SupervisorOutput:
        if not math.isfinite(now_s):
            raise ValueError("now_s must be finite")
        reset_walk = False
        reset_animation = False
        if self.state is AnimationState.RAMP_TO_ZERO:
            elapsed = max(0.0, now_s - self._entered_at)
            if elapsed >= self.RAMP_S:
                if self._ramp_marks:
                    self._transition(AnimationState.SETTLE, now_s)
                else:
                    self._transition(AnimationState.WALK, now_s)
            else:
                return self._output(command_scale=max(0.0, 1.0 - elapsed / self.RAMP_S))

        if self.state is AnimationState.SETTLE:
            if now_s - self._entered_at >= self.SETTLE_TIMEOUT_S:
                self._transition(AnimationState.WALK, now_s)
            elif self._settle_ok(health):
                if self._settle_good_since is None:
                    self._settle_good_since = now_s
                if now_s - self._settle_good_since >= self.SETTLE_DWELL_S:
                    self._transition(AnimationState.ANIMATE, now_s)
                    self._animate_started_at = now_s
                    self._stop_at_s = None
                    reset_animation = True
            else:
                self._settle_good_since = None

        if self.state is AnimationState.ANIMATE:
            assert self._animate_started_at is not None
            elapsed = max(0.0, now_s - self._animate_started_at)
            duration = self._stop_at_s if self._stop_at_s is not None else self.animation_duration_s
            if elapsed >= duration:
                self._transition(AnimationState.RETURN, now_s)
                reset_walk = True
            else:
                reference_elapsed = elapsed
                if self._stop_at_s is not None and elapsed >= self._stop_at_s - self.exit_hold_s:
                    # Use the trained final standing hold after an early cycle stop.
                    reference_elapsed += self.animation_duration_s - self._stop_at_s
                return self._output(
                    animation_elapsed_s=reference_elapsed,
                    animation_blend=min(1.0, elapsed / self.ENTRY_BLEND_S),
                    reset_animation_runtime=reset_animation,
                )

        if self.state is AnimationState.RETURN:
            elapsed = max(0.0, now_s - self._entered_at)
            if elapsed >= self.RETURN_BLEND_S:
                self._transition(AnimationState.WALK, now_s)
            else:
                return self._output(
                    animation_blend=max(0.0, 1.0 - elapsed / self.RETURN_BLEND_S),
                    reset_walking_runtime=reset_walk,
                )

        return self._output(
            reset_walking_runtime=reset_walk, reset_animation_runtime=reset_animation
        )

    def _settle_ok(self, health: StateHealth | None) -> bool:
        if health is None:
            return False
        if self._settle_last_tick is not None and health.tick <= self._settle_last_tick:
            return False
        if (
            len(health.quaternion_wxyz) != 4
            or len(health.gyro) != 3
            or len(health.joint_positions) != 12
            or len(health.joint_velocities) != 12
        ):
            return False
        self._settle_last_tick = health.tick
        values = (*health.quaternion_wxyz, *health.joint_positions, *health.joint_velocities, *health.gyro)
        if (
            not all(math.isfinite(x) for x in values)
            or not math.isfinite(health.age_s)
            or health.age_s < 0.0
            or health.age_s > self.MAX_STATE_AGE_S
        ):
            return False
        qw, qx, qy, qz = health.quaternion_wxyz
        norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if abs(norm - 1.0) > 0.05:
            return False
        # Roll/pitch magnitude from a normalized WXYZ quaternion.
        roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
        gyro_norm = math.sqrt(sum(x * x for x in health.gyro))
        rms_dq = math.sqrt(sum(x * x for x in health.joint_velocities) / 12)
        rms_q = math.sqrt(sum((x - y) ** 2 for x, y in zip(health.joint_positions, self.standing_q)) / 12)
        tilt = math.hypot(roll, pitch)
        return tilt <= 0.20 and gyro_norm <= 0.25 and rms_dq <= 0.5 and rms_q <= 0.15

    def _transition(self, state: AnimationState, now_s: float) -> None:
        self.state = state
        self._entered_at = now_s
        self._settle_good_since = None
        self._settle_last_tick = None
        self.epoch += 1

    def _output(
        self,
        *,
        command_scale: float = 1.0,
        animation_elapsed_s: float | None = None,
        animation_blend: float = 0.0,
        reset_walking_runtime: bool = False,
        reset_animation_runtime: bool = False,
    ) -> SupervisorOutput:
        return SupervisorOutput(self.state, command_scale, animation_elapsed_s, animation_blend, self.epoch, reset_walking_runtime, reset_animation_runtime)
