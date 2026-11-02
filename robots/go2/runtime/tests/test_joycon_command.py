import pytest
import torch

from dog_training_deploy.cli.command_event import CommandEvent
from dog_training_deploy.cli.joycon_command import JoyConCommandSource


class FakeJoystick:
    def __init__(self, name="Joy-Con (R)", axes=(0.0, 0.0), buttons=None, connected=True):
        self.name, self.axes, self.buttons, self.connected = name, axes, buttons or {}, connected

    def get_name(self): return self.name
    def get_numaxes(self): return 2
    def get_numbuttons(self): return 16
    def get_axis(self, axis): return self.axes[axis]
    def get_button(self, button): return self.buttons.get(button, 0)
    def get_init(self): return self.connected
    def init(self): pass


class FakePygame:
    JOYBUTTONDOWN = 1
    JOYBUTTONUP = 2
    QUIT = 3
    def __init__(self, joystick):
        self.joystick = joystick
        self.joystick_module = self
        self.event = self
        self.joystick = self
        self.events = []
    def get_count(self): return 1 if self.joy.connected else 0
    @property
    def joy(self): return self._joy
    @joy.setter
    def joy(self, value): self._joy = value
    def Joystick(self, index): return self._joy
    def init(self): pass
    def get(self):
        result, self.events = self.events, []
        return result


def source(axes=(0.0, 0.0), buttons=None):
    joy = FakeJoystick(axes=axes, buttons=buttons)
    pg = FakePygame(joy)
    pg.joy = joy
    limits = torch.tensor([[-1., 1.], [-2., 2.], [-3., 3.], [-4., 4.], [-5., 5.], [-6., 6.]])
    result = JoyConCommandSource(torch.zeros(6), limits, pygame_module=pg)
    result.start()
    return result, pg


@pytest.mark.parametrize("buttons, dimension, limit", [({}, 2, 3.), ({5: 1}, 1, 2.)])
def test_axes_map_forward_and_turn_or_r_bumper_strafe_with_limits(buttons, dimension, limit):
    cmd, pg = source(axes=(-1.0, -1.0), buttons=buttons)
    assert cmd.poll() == []
    expected = torch.zeros(6)
    expected[0], expected[dimension] = 1., limit
    assert torch.allclose(cmd.snapshot(), expected)
    pg.joy.axes = (1.0, 1.0)
    cmd.poll()
    assert torch.allclose(cmd.snapshot(), -expected)


@pytest.mark.parametrize("buttons, expected", [({}, [-0.5, 0., 1.5]), ({5: 1}, [-0.5, 1., 0.])])
def test_dead_zone_and_proportional_scale(buttons, expected):
    cmd, pg = source(axes=(0.04, 0.04), buttons=buttons)
    cmd.poll()
    assert cmd.snapshot().abs().sum() == 0
    pg.joy.axes = (-0.5, 0.5)
    cmd.poll()
    assert torch.allclose(cmd.snapshot()[:3], torch.tensor(expected))


def test_y_press_emits_mark_once_until_release():
    cmd, pg = source()
    pg.events = [type("E", (), {"type": 1, "button": 3})()]
    events = cmd.poll()
    assert isinstance(events[0], CommandEvent)
    assert [(e.key, e.epoch) for e in events] == [("m", 0)]
    assert cmd.poll() == []
    pg.events = [type("E", (), {"type": 2, "button": 3})()]
    cmd.poll()
    pg.events = [type("E", (), {"type": 1, "button": 3})()]
    events = cmd.poll()
    assert isinstance(events[0], CommandEvent)
    assert [(e.key, e.epoch) for e in events] == [("m", 0)]


def test_x_stop_latches_until_stick_recenters():
    cmd, pg = source(axes=(0.0, -1.0))
    cmd.poll()
    pg.events = [type("E", (), {"type": 1, "button": 2})()]
    cmd.poll()
    assert cmd.snapshot()[:2].abs().sum() == 0
    pg.events = [type("E", (), {"type": 2, "button": 2})()]
    cmd.poll()
    pg.joy.axes = (0.0, -1.0)
    cmd.poll()
    assert cmd.snapshot()[:2].abs().sum() == 0
    pg.joy.axes = (0.0, 0.0)
    cmd.poll()
    pg.joy.axes = (0.0, -1.0)
    cmd.poll()
    assert cmd.snapshot()[0] > 0


def test_missing_or_wrong_device_fails_at_start():
    joy = FakeJoystick(name="Pro Controller")
    pg = FakePygame(joy)
    pg.joy = joy
    with pytest.raises(RuntimeError, match="right Joy-Con"):
        JoyConCommandSource(torch.zeros(6), torch.ones((6, 2)), pygame_module=pg).start()


def test_disconnect_neutralizes_and_reconnect_requires_center():
    cmd, pg = source(axes=(0.0, -1.0))
    cmd.poll()
    pg.joy.connected = False
    cmd.poll()
    assert cmd.snapshot().abs().sum() == 0
    pg.joy.connected = True
    pg.joy.axes = (0.0, -1.0)
    cmd.poll()
    assert cmd.snapshot().abs().sum() == 0
    pg.joy.axes = (0.0, 0.0)
    cmd.poll()
    pg.joy.axes = (0.0, -1.0)
    cmd.poll()
    assert cmd.snapshot()[0] > 0
