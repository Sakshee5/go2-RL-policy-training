from __future__ import annotations

import os
import select
import sys
import termios
import tty
import time
from dataclasses import dataclass
from threading import Lock, Thread

import torch

from dog_training_deploy.go2.locomotion_runtime import (
    COMMAND_NAMES,
    COMMAND_STEPS,
    clamp_command,
)

# Incremental keyboard map for the 6D velocity and posture command.
KEY_DELTAS = {
    "w": (0, +1),
    "s": (0, -1),
    "a": (1, +1),
    "d": (1, -1),
    "q": (2, +1),
    "e": (2, -1),
    "i": (3, +1),
    "k": (3, -1),
    "j": (4, +1),
    "l": (4, -1),
    "o": (5, +1),
    "h": (5, -1),
}


@dataclass(frozen=True, slots=True)
class KeyboardEvent:
    key: str
    timestamp_s: float
    epoch: int


class KeyboardCommandSource:
    """Read incremental 6D velocity and posture commands from a raw terminal."""

    def __init__(self, command: torch.Tensor, command_limits: torch.Tensor) -> None:
        self._lock = Lock()
        self._command = command.clone()
        self._limits = command_limits
        self._steps = torch.tensor(
            COMMAND_STEPS, dtype=torch.float32, device=command.device
        )
        self._running = False
        self._thread: Thread | None = None
        self._old_term: list | None = None
        self._events: list[KeyboardEvent] = []
        self._epoch = 0
        self._movement_enabled = True
        self._last_terminal_at: dict[str, float] = {"b": float("-inf"), "m": float("-inf")}

    def start(self) -> None:
        if not sys.stdin.isatty():
            raise RuntimeError("Keyboard teleop requires an interactive terminal.")
        self._old_term = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        os.set_blocking(sys.stdin.fileno(), False)
        self._running = True
        self._thread = Thread(target=self._loop, name="keyboard-teleop", daemon=True)
        self._thread.start()
        print(
            "Keyboard teleop: W/S vx, A/D vy, Q/E yaw, I/K pitch, J/L roll, "
            "O/H height, X stop velocity, Z zero all, B ramp neutral, M selected action."
        )
        self._print_command()

    def stop(self) -> None:
        self._running = False
        if self._old_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_term)
            os.set_blocking(sys.stdin.fileno(), True)
            self._old_term = None

    def snapshot(self) -> torch.Tensor:
        with self._lock:
            return self._command.clone()

    def drain_events(self) -> list[KeyboardEvent]:
        with self._lock:
            events = self._events
            self._events = []
            return events

    def advance_epoch(self, epoch: int) -> None:
        """Atomically advance the event epoch and discard unread terminal input."""
        with self._lock:
            self._epoch = epoch
            self._events = []
            if self._old_term is not None:
                termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)

    def neutralize(self) -> None:
        with self._lock:
            self._command.zero_()

    def set_movement_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._movement_enabled = enabled

    def _print_command(self) -> None:
        with self._lock:
            values = self._command.detach().cpu().tolist()
        printable = ", ".join(
            f"{name}={value:+.2f}" for name, value in zip(COMMAND_NAMES, values)
        )
        print(f"[teleop] {printable}")

    def _apply_key(self, key: str) -> None:
        changed = False
        with self._lock:
            changed = self._apply_key_locked(key)
        if changed:
            self._print_command()

    def _apply_key_locked(self, key: str) -> bool:
        """Apply a byte while holding ``_lock`` so epoch tagging is atomic."""
        changed = False
        now_s = time.perf_counter()
        key = key.lower()
        if key == "z":
            self._command.zero_()
            self._events.append(KeyboardEvent(key, now_s, self._epoch))
            changed = True
        elif key == "x":
            self._command[:3].zero_()
            changed = True
        elif key in {"b", "m"}:
            previous = self._last_terminal_at[key]
            self._last_terminal_at[key] = now_s
            # Account for terminal repeats even while a non-WALK epoch drops them.
            if now_s - previous >= 0.30:
                self._events.append(KeyboardEvent(key, now_s, self._epoch))
                changed = True
        elif key in KEY_DELTAS:
            if not self._movement_enabled:
                return False
            dim, direction = KEY_DELTAS[key]
            self._command[dim] += direction * self._steps[dim]
            self._command.copy_(clamp_command(self._command, self._limits))
            changed = True
        return changed

    def _loop(self) -> None:
        fd = sys.stdin.fileno()
        while self._running:
            ready, _, _ = select.select([fd], [], [], 0.05)
            if not ready:
                continue
            try:
                with self._lock:
                    data = os.read(fd, 64)
                    changed = False
                    for byte in data:
                        changed = self._apply_key_locked(chr(byte)) or changed
            except BlockingIOError:
                continue
            if changed:
                self._print_command()
