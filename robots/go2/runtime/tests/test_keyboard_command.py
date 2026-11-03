import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest
import torch

from dog_training_deploy.cli.command_event import CommandEvent
from dog_training_deploy.cli.keyboard_command import KeyboardCommandSource
from dog_training_deploy.cli.locomotion_controller import parse_args


@pytest.fixture
def source():
    source = KeyboardCommandSource(torch.ones(6), torch.tensor([[-1., 1.]] * 6), speed=.5)
    source.start()
    yield source
    source.stop()


def event(source, kind, **fields):
    pygame.event.post(pygame.event.Event(kind, **fields))
    return source.drain_events()


def test_hold_release_and_repeat_use_preset_speed(source):
    assert source.snapshot().count_nonzero() == 0
    event(source, pygame.KEYDOWN, key=pygame.K_w, repeat=False)
    assert source.snapshot().tolist() == [.5, 0, 0, 0, 0, 0]
    event(source, pygame.KEYDOWN, key=pygame.K_w, repeat=True)
    assert source.snapshot()[0] == .5
    event(source, pygame.KEYUP, key=pygame.K_w)
    assert source.snapshot().count_nonzero() == 0


@pytest.mark.parametrize("key,dim,sign", [
    (pygame.K_s, 0, -1), (pygame.K_a, 1, 1), (pygame.K_d, 1, -1),
    (pygame.K_q, 2, 1), (pygame.K_e, 2, -1), (pygame.K_i, 3, 1),
    (pygame.K_k, 3, -1), (pygame.K_j, 4, 1), (pygame.K_l, 4, -1),
    (pygame.K_o, 5, 1), (pygame.K_h, 5, -1),
])
def test_all_commands_return_to_zero_on_release(source, key, dim, sign):
    event(source, pygame.KEYDOWN, key=key)
    assert source.snapshot()[dim] * sign > 0
    assert source.snapshot().count_nonzero() == 1
    event(source, pygame.KEYUP, key=key)
    assert source.snapshot().count_nonzero() == 0


def test_opposing_keys_cancel_and_diagonal_release_preserves_other_axis(source):
    for key in (pygame.K_w, pygame.K_s, pygame.K_a):
        event(source, pygame.KEYDOWN, key=key)
    assert source.snapshot()[0] == 0
    event(source, pygame.KEYUP, key=pygame.K_s)
    assert source.snapshot()[:2].tolist() == [.5, .5]
    event(source, pygame.KEYUP, key=pygame.K_w)
    assert source.snapshot()[:2].tolist() == [0, .5]


def test_speed_keys_adjust_preset_and_respect_limits(source):
    event(source, pygame.KEYDOWN, key=pygame.K_EQUALS)
    event(source, pygame.KEYUP, key=pygame.K_EQUALS)
    event(source, pygame.KEYDOWN, key=pygame.K_w)
    assert source.snapshot()[0] == pytest.approx(.6)
    event(source, pygame.KEYDOWN, key=pygame.K_MINUS)
    assert source.snapshot()[0] == pytest.approx(.5)
    for _ in range(20):
        event(source, pygame.KEYUP, key=pygame.K_EQUALS)
        event(source, pygame.KEYDOWN, key=pygame.K_EQUALS)
    assert source.snapshot()[0] == 1
    for _ in range(20):
        event(source, pygame.KEYUP, key=pygame.K_MINUS)
        event(source, pygame.KEYDOWN, key=pygame.K_MINUS)
    assert source.snapshot()[0] == pytest.approx(.1)


def test_repeat_does_not_change_speed(source):
    event(source, pygame.KEYDOWN, key=pygame.K_EQUALS)
    event(source, pygame.KEYDOWN, key=pygame.K_EQUALS, repeat=True)
    event(source, pygame.KEYDOWN, key=pygame.K_w)
    assert source.snapshot()[0] == pytest.approx(.6)


@pytest.mark.parametrize("key", [pygame.K_x, pygame.K_z, pygame.K_SPACE])
def test_stop_requires_release_before_rearming(source, key):
    event(source, pygame.KEYDOWN, key=pygame.K_w)
    event(source, pygame.KEYDOWN, key=key)
    assert source.snapshot().count_nonzero() == 0
    event(source, pygame.KEYDOWN, key=pygame.K_w, repeat=True)
    assert source.snapshot().count_nonzero() == 0
    event(source, pygame.KEYUP, key=pygame.K_w)
    event(source, pygame.KEYUP, key=key)
    event(source, pygame.KEYDOWN, key=pygame.K_w)
    assert source.snapshot()[0] == .5


def test_focus_loss_stops_and_requires_fresh_press(source):
    event(source, pygame.KEYDOWN, key=pygame.K_w)
    event(source, pygame.WINDOWFOCUSLOST)
    assert source.snapshot().count_nonzero() == 0
    event(source, pygame.KEYDOWN, key=pygame.K_a)
    event(source, pygame.WINDOWFOCUSGAINED)
    event(source, pygame.KEYDOWN, key=pygame.K_w, repeat=True)
    assert source.snapshot().count_nonzero() == 0
    for key in (pygame.K_w, pygame.K_a):
        event(source, pygame.KEYUP, key=key)
    event(source, pygame.KEYDOWN, key=pygame.K_w)
    assert source.snapshot()[0] == .5


def test_action_events_and_disabled_movement_do_not_resume_held_keys(source):
    event(source, pygame.KEYDOWN, key=pygame.K_w)
    events = event(source, pygame.KEYDOWN, key=pygame.K_m)
    assert isinstance(events[0], CommandEvent)
    assert [(e.key, e.epoch) for e in events] == [("m", 0)]
    assert event(source, pygame.KEYDOWN, key=pygame.K_m, repeat=True) == []
    source.neutralize()
    source.set_movement_enabled(False)
    event(source, pygame.KEYDOWN, key=pygame.K_a)
    source.advance_epoch(4)
    source.set_movement_enabled(True)
    source.drain_events()
    assert source.snapshot().count_nonzero() == 0
    event(source, pygame.KEYUP, key=pygame.K_w)
    event(source, pygame.KEYDOWN, key=pygame.K_w)
    assert source.snapshot()[0] == .5
    event(source, pygame.KEYUP, key=pygame.K_m)
    events = event(source, pygame.KEYDOWN, key=pygame.K_m)
    assert [(e.key, e.epoch) for e in events] == [("m", 4)]


def test_epoch_discards_queued_action_requests(source):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m))
    source.advance_epoch(1)
    assert source.drain_events() == []


@pytest.mark.parametrize("key,name", [(pygame.K_b, "b"), (pygame.K_z, "z"), (pygame.K_SPACE, "z")])
def test_action_stop_events_are_available_during_playback(source, key, name):
    source.set_movement_enabled(False)
    assert [e.key for e in event(source, pygame.KEYDOWN, key=key)] == [name]


def test_takeover_discards_queued_movement(source):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w))
    source.discard_pending_input()
    source.drain_events()
    assert source.snapshot().count_nonzero() == 0
    event(source, pygame.KEYDOWN, key=pygame.K_w, repeat=True)
    assert source.snapshot().count_nonzero() == 0
    event(source, pygame.KEYUP, key=pygame.K_w)
    event(source, pygame.KEYDOWN, key=pygame.K_w)
    assert source.snapshot()[0] == .5


@pytest.mark.parametrize("kind,fields", [(pygame.QUIT, {}), (pygame.KEYDOWN, {"key": pygame.K_ESCAPE})])
def test_close_exits_controller(source, kind, fields):
    with pytest.raises(KeyboardInterrupt):
        event(source, kind, **fields)
    assert source.snapshot().count_nonzero() == 0


def test_cli_keyboard_speed():
    assert parse_args(["--teleop"]).speed == .5
    assert parse_args(["--teleop", "keyboard", "--speed", "0.75"]).speed == .75


@pytest.mark.parametrize("speed", ["0", "-1", "nan", "inf"])
def test_invalid_speed(speed):
    with pytest.raises(SystemExit):
        parse_args(["--speed", speed])


def test_directional_command_limits():
    source = KeyboardCommandSource(torch.zeros(6), torch.tensor([[-.2, .8], [-.1, .1]] + [[-1., 1.]] * 4))
    source.start()
    try:
        event(source, pygame.KEYDOWN, key=pygame.K_s)
        event(source, pygame.KEYDOWN, key=pygame.K_a)
        assert source.snapshot()[:2].tolist() == pytest.approx([-.2, .1])
    finally:
        source.stop()
