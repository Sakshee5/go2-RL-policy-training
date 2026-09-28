"""Control scheduling for asynchronous LowState samples; no DDS dependency."""
from dataclasses import dataclass


@dataclass(frozen=True)
class StreamStep:
    ready: bool
    reset: bool
    control_s: float
    reason: str = ""


class StateStreamClock:
    """Use simulated milliseconds for sim playback and monotonic time on hardware.

    Duplicate samples are normal. A reset or prolonged gap invalidates the active
    behavior; its old animation phase and action history must never resume.
    """

    def __init__(self, *, simulated: bool, period_s: float = .02, timeout_s: float = .1):
        self.simulated = simulated
        self.period_s = period_s
        self.timeout_s = timeout_s
        self.last_tick = None
        self.last_progress_s = None
        self.control_s = 0.0
        self.last_control_s = None
        self.suspended = False

    def update(self, *, tick: int, now_s: float, age_s: float, valid: bool = True) -> StreamStep:
        if not valid or age_s > self.timeout_s:
            return self._suspend("invalid or stale LowState")
        if self.last_tick is None:
            self.last_tick = tick
            self.last_progress_s = now_s
            self.control_s = 0.0 if self.simulated else now_s
        elif tick < self.last_tick:
            self.last_tick = tick
            self.last_progress_s = now_s
            return self._suspend("LowState tick reset")
        elif tick == self.last_tick:
            if now_s - self.last_progress_s > self.timeout_s:
                return self._suspend("waiting for LowState progress")
            return StreamStep(False, False, self.control_s, "duplicate LowState")
        else:
            delta_s = (tick - self.last_tick) * .001
            self.last_tick = tick
            self.last_progress_s = now_s
            if not self.suspended:
                self.control_s = self.control_s + delta_s if self.simulated else now_s
        if self.suspended:
            self.suspended = False
            self.last_control_s = None
            if not self.simulated:
                self.control_s = now_s
        if self.last_control_s is not None and self.control_s - self.last_control_s < self.period_s - 1e-8:
            return StreamStep(False, False, self.control_s, "waiting for control period")
        self.last_control_s = self.control_s
        return StreamStep(True, False, self.control_s)

    def _suspend(self, reason: str) -> StreamStep:
        reset = not self.suspended
        self.suspended = True
        return StreamStep(False, reset, self.control_s, reason)
