"""Contact synchronization and planar tracking preserve other gait rewards."""

from types import SimpleNamespace

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv  # noqa: F401
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg
from go2_rl_skills_v1.task_families.locomotion.mdp.rewards import feet_gait, track_linear_velocity
from go2_rl_skills_v1.tasks.go2.locomotion_terms import hip_deviation_l2


def test_hip_penalty_preserves_small_corrections_and_ignores_sagittal_motion():
    nominal = torch.tensor([[-.1, .9, -1.8, .1, .9, -1.8,
                             -.1, .9, -1.8, .1, .9, -1.8]])
    positions = nominal.repeat(4, 1)
    hips = [0, 3, 6, 9]
    positions[1, hips] += torch.tensor([.05, -.05, .05, -.05])
    # Front cinch / rear splay, and the reverse, should both cost the same.
    positions[2, hips] += torch.tensor([-.3, .3, .3, -.3])
    positions[3, hips] += torch.tensor([.3, -.3, -.3, .3])
    positions[:, [1, 4, 7, 10]] += 1.
    positions.requires_grad_()
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(
        joint_pos=positions, default_joint_pos=nominal))})
    cfg = SceneEntityCfg("robot", joint_ids=hips)
    cost = hip_deviation_l2(env, cfg, tolerance=.1)
    torch.testing.assert_close(cost, torch.tensor([0., 0., .16, .16]))
    cost.sum().backward()
    assert positions.grad[2, 0] < 0
    assert positions.grad[2, 6] > 0
    assert positions.grad[:, [1, 4, 7, 10]].count_nonzero() == 0


@pytest.mark.parametrize("tolerance", [-.1, float("nan"), float("inf")])
def test_hip_penalty_rejects_invalid_tolerance(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        hip_deviation_l2(None, SceneEntityCfg("robot"), tolerance=tolerance)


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


def test_foot_shank_clearance_ignores_own_leg_and_penalizes_near_other_leg():
    from go2_rl_skills_v1.tasks.go2.locomotion_terms import foot_shank_clearance_l2
    # Parallel 20 cm shanks. Move the second leg next to the first foot.
    feet = torch.tensor([[[0., 0., 0.], [0., .3, 0.]],
                         [[0., 0., 0.], [0., .08, 0.]]])
    knees = feet + torch.tensor([0., 0., .2])
    env = SimpleNamespace(scene={'robot': SimpleNamespace(data=SimpleNamespace(
        site_pos_w=feet, body_link_pos_w=knees))})
    cfg = SceneEntityCfg('robot', site_ids=[0, 1], body_ids=[0, 1])
    cost = foot_shank_clearance_l2(env, cfg, clearance=.04, foot_radius=.02, shank_radius=.03)
    torch.testing.assert_close(cost, torch.tensor([0., .125]))
    # Rigid translation must not change clearance, including vertical translation.
    feet += torch.tensor([1., 2., 3.])
    knees += torch.tensor([1., 2., 3.])
    torch.testing.assert_close(foot_shank_clearance_l2(
        env, cfg, clearance=.04, foot_radius=.02, shank_radius=.03), cost)


def test_foot_shank_clearance_handles_collapsed_segments_without_nan():
    from go2_rl_skills_v1.tasks.go2.locomotion_terms import foot_shank_clearance_l2
    feet = torch.zeros(1, 2, 3)
    env = SimpleNamespace(scene={'robot': SimpleNamespace(data=SimpleNamespace(
        site_pos_w=feet, body_link_pos_w=feet.clone()))})
    cfg = SceneEntityCfg('robot', site_ids=[0, 1], body_ids=[0, 1])
    result = foot_shank_clearance_l2(env, cfg)
    assert torch.isfinite(result).all() and result.item() > 0


@pytest.mark.parametrize('clearance', [0., -.1, float('nan')])
def test_foot_shank_clearance_rejects_invalid_margin(clearance):
    from go2_rl_skills_v1.tasks.go2.locomotion_terms import foot_shank_clearance_l2
    with pytest.raises(ValueError, match='clearance'):
        foot_shank_clearance_l2(None, SceneEntityCfg('robot'), clearance=clearance)


def test_self_contact_penalty_catches_contact_earlier_in_history():
    from go2_rl_skills_v1.tasks.go2.locomotion_terms import self_contact_cost
    history = torch.zeros(2, 3, 4, 3)
    history[0, 1, 0, 2] = 4.
    env = SimpleNamespace(scene={'self': SimpleNamespace(data=SimpleNamespace(force_history=history))})
    torch.testing.assert_close(self_contact_cost(env, 'self'), torch.tensor([1., 0.]))


def test_front_rear_width_cost_uses_body_frame_and_allows_small_difference():
    from go2_rl_skills_v1.tasks.go2.locomotion_terms import front_rear_width_l2
    feet = torch.tensor([[[.2,-.12,0.],[.2,.12,0.],[-.2,-.12,0.],[-.2,.12,0.]],
                         [[.2,-.12,0.],[.2,.12,0.],[-.2,-.16,0.],[-.2,.16,0.]]])
    position = torch.zeros(2,3)
    quaternion = torch.tensor([[1.,0.,0.,0.]]).repeat(2,1)
    env = SimpleNamespace(scene={'robot': SimpleNamespace(data=SimpleNamespace(
        site_pos_w=feet, root_link_pos_w=position, root_link_quat_w=quaternion))})
    cfg = SceneEntityCfg('robot', site_ids=[0,1,2,3])
    torch.testing.assert_close(front_rear_width_l2(env,cfg),torch.tensor([0.,1.]))
    rotated = feet.clone()
    rotated[:,:,0], rotated[:,:,1] = -feet[:,:,1], feet[:,:,0]
    env.scene['robot'].data.site_pos_w = rotated + torch.tensor([2.,3.,1.])
    env.scene['robot'].data.root_link_pos_w = torch.tensor([[2.,3.,1.]]).repeat(2,1)
    env.scene['robot'].data.root_link_quat_w = torch.tensor([[2**-.5,0.,0.,2**-.5]]).repeat(2,1)
    torch.testing.assert_close(front_rear_width_l2(env,cfg),torch.tensor([0.,1.]),atol=1e-5,rtol=1e-5)


def test_bound_roll_cost_uses_body_axis_and_leaves_pitch_and_yaw_free():
    from go2_rl_skills_v1.tasks.go2.locomotion_terms import body_roll_rate_l2

    data = SimpleNamespace(root_link_ang_vel_b=torch.tensor([
        [0., 2., 3.], [.5, 2., 3.], [-.5, -2., -3.],
    ]))
    env = SimpleNamespace(scene={'robot': SimpleNamespace(data=data)})
    torch.testing.assert_close(body_roll_rate_l2(env), torch.tensor([0., .25, .25]))


def test_mechanical_power_cost_counts_both_work_signs_without_pair_matching():
    from go2_rl_skills_v1.tasks.go2.locomotion_terms import joint_power_l1
    data = SimpleNamespace(
        qfrc_actuator=torch.tensor([[2., -3., 4.], [2., -3., 4.], [0., 0., 0.]]),
        joint_vel=torch.tensor([[3., 2., 0.], [-3., -2., 0.], [8., 8., 8.]]),
    )
    env = SimpleNamespace(scene={'robot': SimpleNamespace(data=data)})
    torch.testing.assert_close(joint_power_l1(env), torch.tensor([12., 12., 0.]))
