"""Forward-only hold-to-run input with real key-release events."""
from __future__ import annotations

import torch

from dog_training_deploy.cli.keyboard_command import KeyboardCommandSource


class HoldKeyboardCommandSource(KeyboardCommandSource):
    """Pump window events on the controller thread; never infer release from repeats."""

    def __init__(self, command: torch.Tensor, command_limits: torch.Tensor, *, speed: float) -> None:
        super().__init__(torch.zeros_like(command), command_limits)
        if not 0 < speed <= float(command_limits[0, 1]):
            raise ValueError("hold speed must be positive and within the policy's forward command limit")
        self._speed = speed
        self._blocked = False
        self._window = None
        self._last_displayed_moving = None

    def start(self) -> None:
        import pygame

        self._pygame = pygame
        pygame.display.init()
        pygame.font.init()
        self._window = pygame.display.set_mode((640, 160))
        pygame.display.set_caption("Go2 hold-to-move")
        self._draw()

    def discard_pending_input(self) -> None:
        """Ignore keys queued during the hardware confirmation prompt."""
        self._pygame.event.clear()
        self.neutralize()
        self._blocked = False

    def _draw(self) -> None:
        pg = self._pygame
        moving = bool(self.snapshot()[0])
        if moving == self._last_displayed_moving:
            return
        self._last_displayed_moving = moving
        self._window.fill((25, 30, 35))
        font = pg.font.Font(None, 27)
        lines = [f"Forward preset: {self._speed:.2f} m/s — {'MOVING' if moving else 'ZERO COMMAND'}",
                 "Hold SPACE to move; release to command zero.",
                 "X stops. Release SPACE before restarting.",
                 "Close window / Esc: exit and damp (no standing hold)."]
        for row, line in enumerate(lines):
            self._window.blit(font.render(line, True, (235, 235, 235)), (14, 12 + row * 35))
        pg.display.flip()

    def neutralize(self) -> None:
        super().neutralize()
        self._blocked = True

    def set_movement_enabled(self, enabled: bool) -> None:
        super().set_movement_enabled(enabled)
        if not enabled:
            self.neutralize()

    def drain_events(self):
        pg = self._pygame
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                self.neutralize()
                raise KeyboardInterrupt
            if event.type == pg.WINDOWFOCUSLOST:
                self.neutralize()
            elif event.type == pg.KEYUP and event.key == pg.K_SPACE:
                self.neutralize()
                self._blocked = False
            elif event.type == pg.KEYDOWN:
                if event.key in (pg.K_x, pg.K_z):
                    self.neutralize()
                elif event.key == pg.K_SPACE and not getattr(event, "repeat", False):
                    if self._movement_enabled and not self._blocked:
                        with self._lock:
                            self._command[0] = self._speed
        self._draw()
        return []

    def stop(self) -> None:
        self.neutralize()
        if self._window is not None:
            self._pygame.display.quit()
            self._pygame.font.quit()
            self._window = None
