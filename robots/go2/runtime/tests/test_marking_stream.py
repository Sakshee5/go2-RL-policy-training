import pytest
import numpy as np

from dog_training_deploy.go2.animation_supervisor import AnimationState, AnimationSupervisor
from dog_training_deploy.go2.state_stream import StateStreamClock
from dog_training_deploy.sim import make_ticked_bridge


class FakeTickedBridge:
    """Small bridge seam: ticks are simulated milliseconds, independent of wall time."""

    def __init__(self):
        self.tick = 0

    def sample(self, sim_ms):
        self.tick = int(sim_ms)
        return self.tick


def test_duplicate_samples_are_not_ready_and_do_not_advance_control():
    clock = StateStreamClock(simulated=True)
    first = clock.update(tick=100, now_s=20.0, age_s=0.0)
    duplicate = clock.update(tick=100, now_s=20.01, age_s=0.0)
    assert first.ready
    assert not duplicate.ready
    assert duplicate.control_s == pytest.approx(first.control_s)
    assert duplicate.reason == "duplicate LowState"


def test_control_runs_only_after_full_period_and_uses_tick_milliseconds():
    bridge = FakeTickedBridge()
    clock = StateStreamClock(simulated=True)
    assert clock.update(tick=bridge.sample(1000), now_s=0.0, age_s=0.0).control_s == 0.0
    short = clock.update(tick=bridge.sample(1005), now_s=99.0, age_s=0.0)
    assert not short.ready
    assert short.reason == "waiting for control period"
    full = clock.update(tick=bridge.sample(1020), now_s=99.001, age_s=0.0)
    assert full.ready
    assert full.control_s == pytest.approx(0.020)


def test_backwards_tick_suspends_then_recovers_from_zero_elapsed():
    clock = StateStreamClock(simulated=True)
    clock.update(tick=1000, now_s=0.0, age_s=0.0)
    clock.update(tick=1100, now_s=0.1, age_s=0.0)
    reset = clock.update(tick=900, now_s=0.2, age_s=0.0)
    assert reset.reset and not reset.ready
    resumed = clock.update(tick=920, now_s=0.21, age_s=0.0)
    assert resumed.ready
    # The global control timeline remains monotonic; supervisor.reset() owns the
    # local animation/playback reset and must be applied by the controller.
    assert resumed.control_s == pytest.approx(0.1)


def test_stale_or_invalid_samples_suspend_once_and_wait_for_forward_progress():
    clock = StateStreamClock(simulated=True)
    clock.update(tick=1000, now_s=0.0, age_s=0.0)
    stale = clock.update(tick=1000, now_s=0.2, age_s=0.2)
    assert stale.reset and not stale.ready
    repeat = clock.update(tick=1000, now_s=0.21, age_s=0.2)
    assert not repeat.reset and not repeat.ready
    resumed = clock.update(tick=1020, now_s=0.22, age_s=0.0)
    assert resumed.ready
    assert resumed.control_s == pytest.approx(0.0)


def test_supervisor_reset_returns_walk_and_invalidates_old_epoch_events():
    standing = (-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8)
    supervisor = AnimationSupervisor(standing)
    assert supervisor.event("m", 0.0, supervisor.epoch)
    old_epoch = supervisor.epoch
    supervisor.reset(0.0)
    assert supervisor.state is AnimationState.WALK
    assert supervisor.epoch != old_epoch
    assert not supervisor.event("m", 0.01, old_epoch)
    assert supervisor.event("b", 1.0, supervisor.epoch)


class _FakeData:
    def __init__(self):
        self.time = 0.0
        # Deliberately stale sensor feedback; the handler must read qpos/qvel.
        self.sensordata = [100.0, 200.0, 300.0, 400.0]
        self.qpos = np.array([1.0, 2.0])
        self.qvel = np.array([0.1, 0.2])
        self.ctrl = np.zeros(2)


class _FakeModel:
    # Actuator order is intentionally permuted: actuator 0 drives joint 1.
    actuator_trnid = np.array([[1, 0], [0, 0]], dtype=np.int32)
    jnt_qposadr = np.array([0, 1], dtype=np.int32)
    jnt_dofadr = np.array([0, 1], dtype=np.int32)


class _FakeBridge:
    def __init__(self, model, data):
        self.num_motor = 2
        self.mj_data = data
        self.low_state = type("LowState", (), {})()


def _command(*values):
    fields = ("q", "dq", "kp", "kd", "tau")
    return type("LowCmd", (), {"motor_cmd": [type("Motor", (), dict(zip(fields, row)))() for row in values]})()


def test_ticked_bridge_caches_immutable_pd_command_and_applies_sensor_feedback():
    data = _FakeData()
    bridge = make_ticked_bridge(_FakeBridge, _FakeModel(), data)
    msg = _command((2.0, 0.0, 3.0, 4.0, 5.0), (4.0, 0.0, 6.0, 7.0, 8.0))
    bridge.LowCmdHandler(msg)
    msg.motor_cmd[0].q = 99.0
    bridge.apply_low_command()
    assert bridge._motor_command[0] == (2.0, 0.0, 3.0, 4.0, 5.0)
    assert data.ctrl == pytest.approx([5.0 + 3.0 * (2.0 - 2.0) + 4.0 * (0.0 - 0.2), 8.0 + 6.0 * (4.0 - 1.0) + 7.0 * (0.0 - 0.1)])
    data.qpos[1] = 1.5
    data.qvel[1] = 0.3
    bridge.apply_low_command()
    assert data.ctrl[0] == pytest.approx(5.0 + 3.0 * 0.5 + 4.0 * -0.3)


def test_ticked_bridge_clears_cached_command_when_simulation_time_rewinds():
    data = _FakeData()
    bridge = make_ticked_bridge(_FakeBridge, _FakeModel(), data)
    bridge.LowCmdHandler(_command((2.0, 0.0, 3.0, 4.0, 5.0), (4.0, 0.0, 6.0, 7.0, 8.0)))
    bridge.apply_low_command()
    data.time = -0.01
    data.ctrl[:] = [9.0, 9.0]
    bridge.apply_low_command()
    assert bridge._motor_command is None
    np.testing.assert_array_equal(data.ctrl, [0.0, 0.0])
