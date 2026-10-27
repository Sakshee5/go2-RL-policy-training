"""Local Pygame input adapter for a Nintendo Switch right Joy-Con."""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from dog_training_deploy.go2.locomotion_runtime import clamp_command

RIGHT_NAME = "Joy-Con (R)"
X_BUTTON = 2
Y_BUTTON = 3
R_BUTTON = 5
DEAD_ZONE = 0.08


@dataclass(frozen=True, slots=True)
class JoyConEvent:
    key: str
    timestamp_s: float
    epoch: int = 0


class JoyConCommandSource:
    """Poll the right Joy-Con and expose velocity and posture commands and mark events."""

    def __init__(self, command: torch.Tensor, command_limits: torch.Tensor, *, pygame_module=None) -> None:
        if pygame_module is None:
            import pygame as pygame_module
        self._pygame = pygame_module
        self._command = command.clone()
        self._limits = command_limits
        self._joy = None
        self._events: list[JoyConEvent] = []
        self._buttons: set[int] = set()
        self._stopped = False
        self._await_center = False
        self._centered = False
        self._movement_enabled = True
        self._epoch = 0

    def start(self) -> None:
        self._pygame.init()
        self._pygame.joystick.init()
        if not self._find_device():
            raise RuntimeError("No right Joy-Con (R) found; connect it before controller takeover.")
        self._pygame.event.get()
        print("Right Joy-Con: stick forward/back and turn; hold R to strafe; Y marks; X stops until centered.")

    def _find_device(self) -> bool:
        try:
            for index in range(self._pygame.joystick.get_count()):
                joy = self._pygame.joystick.Joystick(index)
                if not joy.get_init():
                    joy.init()
                if RIGHT_NAME.casefold() in joy.get_name().casefold() and joy.get_numaxes() >= 2 and joy.get_numbuttons() > Y_BUTTON:
                    self._joy = joy
                    return True
        except Exception:
            self._joy = None
        self._joy = None
        return False

    def snapshot(self) -> torch.Tensor:
        return self._command.clone()

    def drain_events(self) -> list[JoyConEvent]:
        events, self._events = self._events, []
        return events

    def neutralize(self) -> None:
        self._command.zero_()

    def advance_epoch(self, epoch: int) -> None:
        self._events.clear()
        self._epoch = epoch

    def set_movement_enabled(self, enabled: bool) -> None:
        self._movement_enabled = enabled
        if not enabled:
            self._command.zero_()

    def poll(self) -> list[JoyConEvent]:
        if self._joy is None or not self._joy.get_init():
            self.neutralize()
            self._await_center = True
            self._centered = False
            self._buttons.clear()
            if not self._find_device():
                return []
        for event in self._pygame.event.get():
            if event.type == getattr(self._pygame, "JOYBUTTONDOWN", -1):
                button = event.button
                if button not in self._buttons:
                    if button == Y_BUTTON:
                        self._events.append(JoyConEvent("m", time.perf_counter(), self._epoch))
                    elif button == X_BUTTON:
                        self._stopped = True
                        self.neutralize()
                self._buttons.add(button)
            elif event.type == getattr(self._pygame, "JOYBUTTONUP", -1):
                self._buttons.discard(event.button)
        if self._joy is None:
            return self.drain_events()
        try:
            horizontal = float(self._joy.get_axis(0))
            vertical = float(self._joy.get_axis(1))
            horizontal_dim = 1 if self._joy.get_button(R_BUTTON) else 2
        except Exception:
            self._joy = None
            self._await_center = True
            self.neutralize()
            return self.drain_events()
        centered = abs(horizontal) <= DEAD_ZONE and abs(vertical) <= DEAD_ZONE
        if self._await_center:
            if centered:
                self._await_center = False
            else:
                self.neutralize()
                return self.drain_events()
        if centered:
            self._centered = True
            if self._stopped:
                self._stopped = False
        if self._stopped or not self._movement_enabled:
            self.neutralize()
        else:
            vx = -vertical if abs(vertical) > DEAD_ZONE else 0.0
            vy = -horizontal if abs(horizontal) > DEAD_ZONE else 0.0
            target = torch.zeros_like(self._command)
            target[0] = vx * max(abs(float(self._limits[0, 0])), abs(float(self._limits[0, 1])))
            target[horizontal_dim] = vy * max(abs(float(self._limits[horizontal_dim, 0])), abs(float(self._limits[horizontal_dim, 1])))
            self._command.copy_(clamp_command(target, self._limits))
        return self.drain_events()
