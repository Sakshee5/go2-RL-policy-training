"""Contact synchronization and planar tracking preserve other gait rewards."""

from types import SimpleNamespace

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv  # noqa: F401
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg
from go2_rl_skills_v1.task_families.locomotion.mdp.rewards import feet_gait, track_linear_velocity


def _score(contacts, offsets=(0.0, 0.0, 0.5, 0.5), *, synchronization_weight=0.0, moving=True):
    contact = torch.tensor([contacts], dtype=torch.float32)
    env = SimpleNamespace(
        device="cpu", step_dt=0.02, episode_length_buf=torch.zeros(1),
        scene={"feet": SimpleNamespace(data=SimpleNamespace(current_contact_time=contact))},
        command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[0.8 if moving else 0., 0., 0.]])),
    )
    return float(feet_gait(env, period=0.6, offset=list(offsets), threshold=0.4,
                           command_threshold=0.1, command_name="twist", sensor_name="feet",
                           synchronization_weight=synchronization_weight).item())


@pytest.mark.parametrize("contacts,expected", (
    ((1, 1, 0, 0), 1.0), ((1, 0, 0, 0), 0.75),
    ((1, 0, 0, 1), 0.5), ((0, 0, 0, 0), 0.5), ((1, 1, 1, 1), 0.5),
))
def test_zero_synchronization_weight_preserves_per_foot_accuracy(contacts, expected):
    assert _score(contacts) == expected


def test_bound_pair_mismatch_is_costly_without_penalizing_correct_bound():
    assert _score((1, 1, 0, 0), synchronization_weight=0.5) == 1.0
    assert _score((1, 0, 0, 0), synchronization_weight=0.5) == 0.5
    assert _score((1, 0, 0, 1), synchronization_weight=0.5) == 0.0


@pytest.mark.parametrize("offsets,contacts", (
    ((0., .5, .5, 0.), (1, 0, 0, 1)),
    ((0., .5, 0., .5), (1, 0, 1, 0)),
))
def test_pairing_follows_gait_offsets(offsets, contacts):
    assert _score(contacts, offsets, synchronization_weight=0.5) == 1.0


def test_standing_disables_both_phase_reward_and_pair_penalty():
    assert _score((1, 0, 0, 1), synchronization_weight=1.0, moving=False) == 0.0


@pytest.mark.parametrize("weight", (-1.0, float("nan"), float("inf")))
def test_invalid_synchronization_weight_is_rejected(weight):
    with pytest.raises(ValueError, match="synchronization_weight"):
        _score((1, 1, 0, 0), synchronization_weight=weight)


def _environment(actual, command):
    return SimpleNamespace(
        scene={"selected": SimpleNamespace(data=SimpleNamespace(
            root_link_lin_vel_b=actual))},
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )


def test_default_matches_original_combined_body_velocity_reward_exactly():
    generator = torch.Generator().manual_seed(2026)
    actual = torch.randn(1024, 3, generator=generator)
    command = torch.randn(1024, 6, generator=generator)
    env = _environment(actual, command)
    expected = torch.exp(-(
        torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
        + 2 * torch.square(actual[:, 2])) / 0.5**2)
    torch.testing.assert_close(
        track_linear_velocity(env, 0.5, "twist", SceneEntityCfg("selected")),
        expected, atol=0, rtol=0,
    )


def test_planar_reward_ignores_vertical_motion_but_retains_both_planar_errors():
    actual = torch.tensor([[0.8, 0., 0.], [0.8, 0., 2.], [0.6, 0.3, -2.]])
    command = torch.tensor([[0.8, 0., 9.]]).expand(3, -1)
    env = _environment(actual, command)
    reward = track_linear_velocity(
        env, 0.5, "twist", SceneEntityCfg("selected"), vertical_weight=0.,
    )
    torch.testing.assert_close(reward, torch.exp(-torch.tensor([0., 0., 0.13]) / .25))


@pytest.mark.parametrize("vertical_weight", [0.25, 1., 2., 4.])
def test_explicit_vertical_contribution_is_per_environment(vertical_weight):
    actual = torch.tensor([[.7, .1, .2], [.5, -.2, -.3]])
    command = torch.tensor([[.8, 0., 0.], [.5, .2, 0.]])
    reward = track_linear_velocity(
        _environment(actual, command), .5, "twist", SceneEntityCfg("selected"),
        vertical_weight=vertical_weight,
    )
    expected = torch.exp(-(torch.tensor([.02, .16])
                           + vertical_weight * torch.tensor([.04, .09])) / .25)
    torch.testing.assert_close(reward, expected)


@pytest.mark.parametrize("vertical_weight", [-1., float("nan"), float("inf"), -float("inf")])
def test_invalid_vertical_contribution_is_rejected(vertical_weight):
    env = _environment(torch.zeros(1, 3), torch.zeros(1, 3))
    with pytest.raises(ValueError, match="vertical_weight"):
        track_linear_velocity(env, .5, "twist", SceneEntityCfg("selected"),
                              vertical_weight=vertical_weight)


@pytest.mark.parametrize("gait", ["Trot", "Pace", "Bound"])
def test_registered_gaits_keep_original_combined_term(gait):
    cfg = load_env_cfg(f"Go2RLSkills-Go2-Locomotion-{gait}-v1")
    terms = [term for term in cfg.rewards.values() if term.func is track_linear_velocity]
    assert len(terms) == (2 if gait == "Bound" else 1)
    combined = cfg.rewards["track_linear_velocity"]
    assert "vertical_weight" not in combined.params
    assert combined.params["std"] == .5
