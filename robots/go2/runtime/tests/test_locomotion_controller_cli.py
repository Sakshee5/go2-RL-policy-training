import math

import pytest

from dog_training_deploy.cli.locomotion_controller import parse_args
from dog_training_deploy.go2.locomotion_runtime import GO2_DAMPING, GO2_STIFFNESS


JOINTS = (
    "fl_hip", "fl_thigh", "fl_calf",
    "fr_hip", "fr_thigh", "fr_calf",
    "rl_hip", "rl_thigh", "rl_calf",
    "rr_hip", "rr_thigh", "rr_calf",
)


def test_pd_gain_cli_defaults_preserve_existing_per_joint_values():
    """Omitted gain flags preserve the locomotion controller's existing policy-joint gains."""
    args = parse_args([])

    assert tuple(getattr(args, f"kp_{joint}") for joint in JOINTS) == GO2_STIFFNESS
    assert tuple(getattr(args, f"kd_{joint}") for joint in JOINTS) == GO2_DAMPING


def test_pd_gain_cli_overrides_individual_joint_values():
    """A named gain option changes only the selected joint's corresponding gain."""
    args = parse_args(["--kp-fl-hip", "31", "--kd-rr-calf", "2.75"])

    kp = tuple(getattr(args, f"kp_{joint}") for joint in JOINTS)
    kd = tuple(getattr(args, f"kd_{joint}") for joint in JOINTS)
    assert kp == (31.0, *GO2_STIFFNESS[1:])
    assert kd == (*GO2_DAMPING[:-1], 2.75)


def test_pd_gain_cli_overrides_multiple_joints_independently():
    """Multiple flags can select unrelated joints and gain types in one invocation."""
    args = parse_args([
        "--kp-fr-thigh", "23.5",
        "--kp-rl-calf", "47",
        "--kd-fl-hip", "0.6",
        "--kd-rr-thigh", "1.4",
    ])

    assert args.kp_fr_thigh == 23.5
    assert args.kp_rl_calf == 47.0
    assert args.kd_fl_hip == 0.6
    assert args.kd_rr_thigh == 1.4
    assert args.kp_fl_thigh == GO2_STIFFNESS[1]
    assert args.kd_rr_calf == GO2_DAMPING[11]


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf", "-inf"])
@pytest.mark.parametrize("flag", ["--kp-fl-hip", "--kd-rr-calf"])
def test_pd_gain_cli_rejects_negative_or_non_finite_values(flag, value):
    """Reject unusable gains before the controller can publish a motor command."""
    with pytest.raises(SystemExit):
        parse_args([flag, value])


def test_teleop_cli_preserves_bare_keyboard_and_fixed_command_modes():
    assert parse_args([]).teleop is None
    assert parse_args(["--teleop"]).teleop == "keyboard"
    assert parse_args(["--teleop", "joycon"]).teleop == "joycon"


def test_teleop_cli_rejects_unknown_mode():
    with pytest.raises(SystemExit):
        parse_args(["--teleop", "gamepad"])

