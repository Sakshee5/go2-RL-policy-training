"""Window-based hold-to-move keyboard input with real key-release events."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from dog_training_deploy.go2.locomotion_runtime import clamp_command

# Each held pair selects opposite directions; releasing both selects neutral.
COMMAND_KEYS = (("w", "s"), ("a", "d"), ("q", "e"),
                ("i", "k"), ("j", "l"), ("o", "h"))
STOP_KEYS = {"x", "z", "space"}


@dataclass(frozen=True, slots=True)
class KeyboardEvent:
    key: str
    timestamp_s: float
    epoch: int


class KeyboardCommandSource:
    """Pump Pygame on the controller thread; never infer release from repeats."""

    def __init__(self, command: torch.Tensor, command_limits: torch.Tensor, *, speed: float = .5) -> None:
        if not math.isfinite(speed) or not 0 < speed <= float(command_limits[0, 1]):
            raise ValueError("speed must be finite, positive and within the forward command limit")
        self._command = torch.zeros_like(command)
        self._limits = command_limits
        self._speed = speed
        self._pressed: set[str] = set()
        self._blocked: set[str] = set()
        self._epoch = 0
        self._movement_enabled = True
        self._focused = True
        self._window = None
        self._last_display = None

    def start(self) -> None:
        import pygame

        self._pygame = pygame
        pygame.display.init()
        pygame.font.init()
        self._window = pygame.display.set_mode((780, 280))
        pygame.display.set_caption("Go2 keyboard control")
        self._draw()

    def stop(self) -> None:
        self.neutralize()
        if self._window is not None:
            self._pygame.display.quit()
            self._pygame.font.quit()
            self._window = None

    def snapshot(self) -> torch.Tensor:
        return self._command.clone()

    def neutralize(self) -> None:
        self._command.zero_()
        # A stop/transition cannot re-arm keys still physically held down.
        self._blocked.update(self._pressed)

    def set_movement_enabled(self, enabled: bool) -> None:
        self._movement_enabled = enabled
        if not enabled:
            self.neutralize()

    def discard_pending_input(self) -> None:
        """Consume releases but discard requests queued during takeover/transitions."""
        self._read_events(discard=True)
        self.neutralize()

    def advance_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        self.discard_pending_input()

    def drain_events(self) -> list[KeyboardEvent]:
        events = self._read_events()
        self._update_command()
        self._draw()
        return events

    def _read_events(self, *, discard: bool = False) -> list[KeyboardEvent]:
        pg = self._pygame
        events = []
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                self.neutralize()
                raise KeyboardInterrupt
            if event.type == pg.WINDOWFOCUSLOST:
                self._focused = False
                self.neutralize()
            elif event.type == pg.WINDOWFOCUSGAINED:
                self._focused = True
            elif event.type == pg.KEYUP:
                key = pg.key.name(event.key)
                self._pressed.discard(key)
                self._blocked.discard(key)
            elif event.type == pg.KEYDOWN:
                key = pg.key.name(event.key)
                repeated = key in self._pressed or getattr(event, "repeat", False)
                self._pressed.add(key)
                if discard or not self._focused:
                    self._blocked.add(key)
                    continue
                if repeated or key in self._blocked:
                    continue
                if key in STOP_KEYS:
                    self.neutralize()
                    events.append(KeyboardEvent("z", time.perf_counter(), self._epoch))
                elif key in {"m", "b"}:
                    events.append(KeyboardEvent(key, time.perf_counter(), self._epoch))
                elif key in {"=", "+", "-"}:
                    delta = -.1 if key == "-" else .1
                    self._speed = min(float(self._limits[0, 1]), max(.1, round(self._speed + delta, 2)))
                elif not self._movement_enabled or self._pressed & STOP_KEYS:
                    self._blocked.add(key)
        return events

    def _update_command(self) -> None:
        if not self._movement_enabled or not self._focused or self._pressed & STOP_KEYS:
            self.neutralize()
            return
        active = self._pressed - self._blocked
        # Speed controls translation. Yaw and posture have separate fixed presets.
        presets = (self._speed, self._speed, .5, .12, .12, .03)
        target = torch.tensor(
            [(int(positive in active) - int(negative in active)) * value
             for (positive, negative), value in zip(COMMAND_KEYS, presets)],
            dtype=self._command.dtype, device=self._command.device,
        )
        self._command.copy_(clamp_command(target, self._limits))

    def _draw(self) -> None:
        state = (self._speed, self._movement_enabled, self._focused, tuple(self._command.tolist()))
        if state == self._last_display:
            return
        self._last_display = state
        pg = self._pygame
        self._window.fill((25, 30, 35))
        font = pg.font.Font(None, 25)
        status = "READY" if self._movement_enabled and self._focused else "MOVEMENT DISABLED"
        lines = [f"Speed: {self._speed:.2f} m/s   +/- adjusts by 0.10   {status}",
                 "Hold W/S: forward/back   A/D: strafe   Q/E: turn (0.5 rad/s)",
                 "Hold I/K: pitch   J/L: roll (0.12 rad)   O/H: height (0.03 m)",
                 "Release keys: neutral. Focus loss: stop. Release before restarting.",
                 "M: selected action   B: ramp to zero / finish current action cycle",
                 "Space / X / Z: zero commands; cancel request / finish current cycle",
                 "Esc / close: exit (hardware damping, no standing hold)",
                 "Command: " + ", ".join(f"{v:+.2f}" for v in self._command.tolist())]
        for row, line in enumerate(lines):
            self._window.blit(font.render(line, True, (235, 235, 235)), (14, 12 + row * 32))
        pg.display.flip()
