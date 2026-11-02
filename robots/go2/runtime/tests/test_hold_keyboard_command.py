import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest
import torch

from dog_training_deploy.cli.hold_keyboard_command import HoldKeyboardCommandSource
from dog_training_deploy.cli.locomotion_controller import parse_args


@pytest.fixture
def source():
    source = HoldKeyboardCommandSource(torch.zeros(6), torch.tensor([[-1., 1.]] * 6), speed=.5)
    source.start()
    yield source
    source.stop()


def event(source, kind, **fields):
    pygame.event.post(pygame.event.Event(kind, **fields))
    source.drain_events()


def test_hold_release_and_repeat_use_fixed_speed(source):
    assert source.snapshot().count_nonzero() == 0
    event(source, pygame.KEYDOWN, key=pygame.K_SPACE, repeat=False)
    assert source.snapshot().tolist() == [.5, 0, 0, 0, 0, 0]
    event(source, pygame.KEYDOWN, key=pygame.K_SPACE, repeat=True)
    assert source.snapshot()[0] == .5
    event(source, pygame.KEYUP, key=pygame.K_SPACE)
    assert source.snapshot().count_nonzero() == 0


def test_focus_loss_and_stop_require_release_before_rearming(source):
    for stop in [(pygame.WINDOWFOCUSLOST, {}), (pygame.KEYDOWN, {"key": pygame.K_x})]:
        event(source, pygame.KEYDOWN, key=pygame.K_SPACE, repeat=False)
        event(source, stop[0], **stop[1])
        assert source.snapshot().count_nonzero() == 0
        event(source, pygame.KEYDOWN, key=pygame.K_SPACE, repeat=True)
        assert source.snapshot().count_nonzero() == 0
        event(source, pygame.KEYUP, key=pygame.K_SPACE)


def test_disabled_movement_cannot_restart_on_repeat(source):
    source.set_movement_enabled(False)
    event(source, pygame.KEYDOWN, key=pygame.K_SPACE)
    assert source.snapshot().count_nonzero() == 0
    source.set_movement_enabled(True)
    event(source, pygame.KEYUP, key=pygame.K_SPACE)
    event(source, pygame.KEYDOWN, key=pygame.K_SPACE)
    assert source.snapshot()[0] == .5


def test_close_exits_controller(source):
    with pytest.raises(KeyboardInterrupt):
        event(source, pygame.QUIT)
    assert source.snapshot().count_nonzero() == 0


def test_cli_hold_speed():
    args = parse_args(["--teleop", "keyboard-hold", "--hold-speed", "0.75"])
    assert args.hold_speed == .75


@pytest.mark.parametrize("speed", ["0", "-1", "nan", "inf"])
def test_invalid_hold_speed(speed):
    with pytest.raises(SystemExit):
        parse_args(["--hold-speed", speed])
