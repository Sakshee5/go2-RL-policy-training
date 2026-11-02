import math

import pytest

from dog_training_deploy.go2.animation_supervisor import (
    AnimationState,
    AnimationSupervisor,
    StateHealth,
)


STANDING = (-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8)


def health(tick=1, **changes):
    values = dict(
        tick=tick,
        age_s=0.01,
        quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        joint_positions=STANDING,
        joint_velocities=(0.0,) * 12,
        gyro=(0.0, 0.0, 0.0),
    )
    values.update(changes)
    return StateHealth(**values)


class TickedBridge:
    """Deterministic LowState stand-in: frozen sim time must not advance tick."""

    def __init__(self):
        self._last_time = None
        self._tick = 0

    def health(self, now_s, **changes):
        if self._last_time is None or now_s > self._last_time:
            self._tick += 1
            self._last_time = now_s
        return health(self._tick, **changes)


def test_b_ramps_all_six_to_zero_and_returns_to_walk():
    """Check the stop ramp completes and returns command ownership to walking without an abrupt transition."""
    s = AnimationSupervisor(STANDING)
    assert s.event("b", 0.0, s.epoch)
    assert s.step(0.0, None).command_scale == pytest.approx(1.0)
    assert s.step(0.25, None).command_scale == pytest.approx(0.5)
    out = s.step(0.5, None)
    assert out.state is AnimationState.WALK
    assert out.command_scale == 1.0


def test_mark_requires_settle_dwell_and_stale_ticks_do_not_accumulate():
    """Require sustained fresh settled state before playback; repeated telemetry must not satisfy the dwell gate."""
    s = AnimationSupervisor(STANDING)
    assert s.event("m", 1.0, s.epoch)
    assert s.step(1.5, health(1)).state is AnimationState.SETTLE
    assert s.step(1.6, health(1)).state is AnimationState.SETTLE
    assert s.step(1.7, health(2)).state is AnimationState.SETTLE
    out = s.step(2.01, health(3))
    assert out.state is AnimationState.ANIMATE
    assert out.reset_animation_runtime
    assert out.animation_elapsed_s == 0.0


@pytest.mark.parametrize("state_time", [0.1, 0.5])
def test_z_cancels_during_ramp_and_settle(state_time):
    """Honor cancellation before playback in both preparatory states so the operator can abandon a queued motion."""
    s = AnimationSupervisor(STANDING)
    assert s.event("m", 0.0, s.epoch)
    if state_time == 0.5:
        assert s.step(state_time, health(1)).state is AnimationState.SETTLE
    assert s.event("z", state_time + 0.01, s.epoch)
    out = s.step(state_time + 0.01, None)
    assert out.state is AnimationState.WALK
    assert out.command_scale == 1.0


def test_settle_timeout_and_all_invalid_gate_inputs_abort():
    """Give up waiting for a settled robot after the timeout instead of leaving an animation request armed indefinitely."""
    s = AnimationSupervisor(STANDING)
    assert s.event("m", 0.0, s.epoch)
    assert s.step(0.5, health(1, age_s=0.2)).state is AnimationState.SETTLE
    assert s.step(1.0, health(2, quaternion_wxyz=(2.0, 0, 0, 0))).state is AnimationState.SETTLE
    assert s.step(3.5, health(3)).state is AnimationState.WALK


def test_events_are_only_eligible_in_current_epoch_and_repeats_need_silence():
    """Ignore buffered and repeated transition keys so terminal autorepeat cannot queue unintended motions."""
    s = AnimationSupervisor(STANDING)
    assert s.event("b", 0.0, s.epoch)
    old_epoch = s.epoch
    assert not s.event("m", 0.1, old_epoch)
    assert s.step(0.5, None).state is AnimationState.WALK
    # Terminal repeats buffered during a ramp are dropped at the epoch boundary.
    assert not s.event("m", 0.6, old_epoch)
    assert s.event("b", 1.0, s.epoch)
    assert not s.event("m", 1.1, s.epoch)
    assert not s.event("m", 1.2, s.epoch)


def test_completion_return_blend_and_reentry_reset_are_explicit():
    """Blend back to walking and reset its history after playback so stale pre-animation observations cannot drive the return."""
    s = AnimationSupervisor(STANDING)
    assert s.event("m", 0.0, s.epoch)
    assert s.step(0.5, health(1)).state is AnimationState.SETTLE
    assert s.step(0.8, health(2)).state is AnimationState.ANIMATE
    out = s.step(8.5, None)
    assert out.state is AnimationState.RETURN
    assert out.reset_walking_runtime
    assert out.animation_blend == pytest.approx(1.0)
    assert s.step(8.65, None).animation_blend == pytest.approx(0.5)
    assert s.step(8.81, None).state is AnimationState.WALK


@pytest.mark.parametrize(
    "bad",
    [
        dict(age_s=math.nan),
        dict(quaternion_wxyz=(1.0, 0.0, 0.0, 1.0)),
        dict(joint_positions=(0.0,) * 11),
        dict(joint_velocities=(1.0,) * 12),
        dict(gyro=(1.0, 0.0, 0.0)),
    ],
)
def test_settle_rejects_stale_nonfinite_and_unhealthy_state(bad):
    """Keep playback gated when telemetry is malformed or the robot is still moving; these samples cannot prove readiness."""
    s = AnimationSupervisor(STANDING)
    assert s.event("m", 0.0, s.epoch)
    assert s.step(0.5, health(1, **bad)).state is AnimationState.SETTLE


def test_settle_requires_monotonic_ticks_and_combined_tilt_limit():
    """Reject stale state and excessive combined tilt even when individual roll and pitch appear acceptable."""
    bridge = TickedBridge()
    s = AnimationSupervisor(STANDING)
    assert s.event("m", 0.0, s.epoch)
    assert s.step(0.5, bridge.health(0.5)).state is AnimationState.SETTLE
    # Same simulation instant gives a stale tick and cannot start dwell.
    assert s.step(0.6, bridge.health(0.5)).state is AnimationState.SETTLE
    # Roll and pitch each pass their individual limits, but combined tilt exceeds .20 rad.
    roll = 0.15
    pitch = 0.15
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    tilted = (cr * cp, sr * cp, cr * sp, sr * sp)
    assert s.step(0.7, bridge.health(0.7, quaternion_wxyz=tilted)).state is AnimationState.SETTLE
    # A backward tick is stale, even with otherwise healthy values.
    assert s.step(0.8, health(1)).state is AnimationState.SETTLE
