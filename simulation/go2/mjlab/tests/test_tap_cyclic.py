"""Continuous reference and stabilization behavior, specified before implementation."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from go2_rl_skills_v1.tasks.go2 import tap_terms
from go2_rl_skills_v1.task_families.reference_tracking.abi import STANDING_Q
from go2_rl_skills_v1.task_families.reference_tracking.task import ReferenceEpisode
from robot_types.reference_policy import ReferencePlaybackCfg
from go2_rl_skills_v1.tasks.go2 import tap


def test_cyclic_reference_repeats_without_resetting_correction_state():
    cfg = ReferencePlaybackCfg(source_duration=1.9, time_scale=1., cycle_count=6, cycle_hold_s=.3)
    episode = ReferenceEpisode.load(tap.TAP_REFERENCE, cfg)
    episode.previous_action[:] = .2
    first = episode.sample(.5 + .7)
    second = episode.sample(.5 + 2.2 + .7)
    assert cfg.motion_duration_s == pytest.approx(13.2)
    assert cfg.episode_duration_s == pytest.approx(14.45)
    assert first["phase"] == pytest.approx(second["phase"])
    np.testing.assert_allclose(first["reference"]["joint_positions"], second["reference"]["joint_positions"])
    np.testing.assert_allclose(second["previous_action"], .2)
    np.testing.assert_allclose(episode.sample(2.5)["reference"]["joint_positions"], STANDING_Q)
    assert not episode.sample(2.2)["done"]
    assert episode.sample(14.45)["done"]


def test_cyclic_schedule_meets_clip_smoothly_at_each_boundary():
    cfg = ReferencePlaybackCfg(source_duration=1.9, time_scale=1., cycle_count=3, cycle_hold_s=.3)
    episode = ReferenceEpisode.load(tap.TAP_REFERENCE, cfg)
    for t in (.5, 2.4, 2.7, 4.6, 4.9):
        before = episode.sample(t-1e-6)["reference"]["joint_positions"]
        after = episode.sample(t+1e-6)["reference"]["joint_positions"]
        np.testing.assert_allclose(before, after, atol=1e-5)
    assert episode.sample(.5+.35)["phase"] == pytest.approx(.35/2.2)
    assert episode.sample(.5+2.2+.35)["phase"] == pytest.approx(.35/2.2)


@pytest.mark.parametrize("kwargs", [{"cycle_count":0}, {"cycle_count":1.5}, {"cycle_hold_s":-.1}])
def test_cyclic_schedule_rejects_invalid_repetition(kwargs):
    with pytest.raises(ValueError):
        ReferencePlaybackCfg(source_duration=1.9, **kwargs)


def test_stable_tap_keeps_abi_and_physics_and_trains_multiple_cycles():
    cfg = tap.go2_tap_cyclic_env_cfg(play=True)
    original = tap.go2_tap_env_cfg(play=True)
    assert cfg.actions["correction"].timing.cycle_count == 5
    assert cfg.episode_length_s == pytest.approx(6.35)
    assert cfg.sim == original.sim
    assert cfg.decimation == original.decimation
    assert cfg.rewards["support_slip"].weight < original.rewards["support_slip"].weight
    assert cfg.rewards["clearance"].weight >= original.rewards["clearance"].weight
    assert cfg.rewards["clearance"].params["std"] == .01


def test_support_joint_stability_permits_tap_joint_motion():
    ref = torch.zeros(1,12)
    term = SimpleNamespace(joint_ids=torch.arange(12), reference_q=lambda: ref)
    data = SimpleNamespace(joint_pos=ref.clone())
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term),
                          scene={"robot":SimpleNamespace(data=data)})
    base = tap_terms.tap_support_joint_tracking(env)
    data.joint_pos[:,3:6] = .5
    assert tap_terms.tap_support_joint_tracking(env).item() == pytest.approx(base.item())
    data.joint_pos[:,0:3] = .15
    assert tap_terms.tap_support_joint_tracking(env) < base


def test_cyclic_native_evaluator_measures_every_cycle():
    from go2_rl_skills_v1.task_families.reference_tracking.evaluation import run_native_evaluation
    class Zero(torch.nn.Module):
        def forward(self, obs):
            return torch.zeros_like(obs[:,:12])
    cfg = tap.go2_tap_cyclic_env_cfg(play=True)
    action = cfg.actions["correction"]
    action.timing = replace(action.timing, cycle_count=2)
    cfg.episode_length_s = action.timing.episode_duration_s
    result = run_native_evaluation(Zero(), action.reference_path,
        nominal_episodes=1, include_disturbances=False, env_cfg=cfg,
        timing=action.timing, motion_foot="FR")
    row = result["episodes"][0]
    assert row["cycle_count"] == 2
    assert len(row["cycle_peak_clearance_m"]) == 2
    assert row["steps"] <= 198
    if row["completed"]:
        assert row["steps"] == 198
    else:
        assert row["fell"] or row["hard_limit_excursion"] or row["nan"]
    assert row["max_body_tilt_rad"] >= 0.
    assert row["max_support_foot_drift_m"] >= 0.
    assert len(row["cycle_support_foot_drift_m"]) == 2
    assert len(row["cycle_body_xy_drift_m"]) == 2


def test_motion_window_lift_reward_requires_achieved_paw_lift():
    heights = torch.tensor([[0., .045, 0., 0.]])
    term = SimpleNamespace(foot_site_ids=torch.arange(4), foot_heights=lambda: heights)
    data = SimpleNamespace(site_pos_w=torch.full((1,4,3),.022))
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term),
                          scene={"robot":SimpleNamespace(data=data)})
    assert tap_terms.tap_motion_lift_progress(env).item() == 0.
    data.site_pos_w[:,1,2] += .045
    assert tap_terms.tap_motion_lift_progress(env).item() == pytest.approx(1.)
    heights[:,1] = 0.
    assert tap_terms.tap_motion_lift_progress(env).item() == 0.


def test_native_clearance_excludes_entry_settling_transient():
    from go2_rl_skills_v1.task_families.reference_tracking.evaluation import run_native_evaluation
    class Zero(torch.nn.Module):
        def forward(self, obs):
            return torch.zeros_like(obs[:,:12])
    cfg = tap.go2_tap_cyclic_env_cfg(play=True)
    action = cfg.actions["correction"]
    action.timing = replace(action.timing, cycle_count=2)
    result = run_native_evaluation(Zero(),action.reference_path,
        nominal_episodes=1,include_disturbances=False,env_cfg=cfg,
        timing=action.timing,motion_foot="FR")
    row = result["episodes"][0]
    assert row["clearance_ratio"] == pytest.approx(max(0.,max(row["cycle_peak_clearance_m"]))/ .03,rel=1e-4)


def test_stance_foot_drift_cost_tracks_the_worst_support_without_saturation():
    feet = torch.zeros(1,4,3)
    anchor = torch.zeros(1,4,2)
    term = SimpleNamespace(foot_site_ids=torch.arange(4), stance_foot_anchor_xy=lambda:anchor)
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _:term),
                          scene={"robot":SimpleNamespace(data=SimpleNamespace(site_pos_w=feet))})
    assert tap_terms.tap_stance_foot_drift_cost(env).item() == pytest.approx(0.)
    feet[:,1,:2] = .2
    assert tap_terms.tap_stance_foot_drift_cost(env).item() == pytest.approx(0.)
    feet[:,0,:2] = .03
    assert tap_terms.tap_stance_foot_drift_cost(env).item() == pytest.approx(4.5)
    feet[:,0,:2] = .06
    assert tap_terms.tap_stance_foot_drift_cost(env).item() == pytest.approx(18.)
    feet[:, (2, 3), :2] = .06
    assert tap_terms.tap_stance_foot_drift_cost(env).item() == pytest.approx(18.)


def test_stance_foot_anchor_is_captured_after_physics_and_survives_cycle_boundaries():
    from mjlab.envs import ManagerBasedRlEnv
    env = ManagerBasedRlEnv(tap.go2_tap_cyclic_env_cfg(play=True),device="cpu")
    try:
        env.reset()
        term = env.action_manager.get_term("correction")
        assert term.foot_anchor_pending.item()
        env.step(torch.zeros(1,12))
        assert not term.foot_anchor_pending.item()
        anchor = term.stance_foot_anchor_xy().clone()
        # MJLab refreshes site kinematics once more after computing rewards.
        torch.testing.assert_close(anchor,env.scene["robot"].data.site_pos_w[:,term.foot_site_ids,:2],atol=.001,rtol=0.)
        env.episode_length_buf[:] = 110
        env.step(torch.zeros(1,12))
        torch.testing.assert_close(term.stance_foot_anchor_xy(),anchor)
        env.reset()
        assert term.foot_anchor_pending.item()
    finally:
        env.close()


def test_support_slip_cost_is_dimensionless_and_intended_supports_cannot_evade_it():
    velocity = torch.zeros(1,4,3)
    grounded = torch.tensor([[False,False,False,False]])
    term = SimpleNamespace(foot_site_ids=torch.arange(4), grounded=lambda:grounded)
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _:term),
                          scene={"robot":SimpleNamespace(data=SimpleNamespace(site_lin_vel_w=velocity))})
    assert tap_terms.tap_support_slip_cost(env).item() == 0.
    velocity[:,(0,2,3),0] = .05
    assert tap_terms.tap_support_slip_cost(env).item() == pytest.approx(1.)
    velocity[:,1,0] = 10.
    assert tap_terms.tap_support_slip_cost(env).item() == pytest.approx(1.)
    velocity[:,(0,2,3),0] = .10
    assert tap_terms.tap_support_slip_cost(env).item() == pytest.approx(4.)
    velocity[:,1,0] = .10
    grounded[:,1] = True
    assert tap_terms.tap_support_slip_cost(env).item() == pytest.approx(4.)


def test_antislip_profile_strengthens_anchoring_and_preserves_single_tap():
    cfg = tap.go2_tap_cyclic_env_cfg(play=True)
    original = tap.go2_tap_env_cfg(play=True)
    assert cfg.rewards["support_slip"].func is tap_terms.tap_support_slip_cost
    assert cfg.rewards["support_slip"].weight == -1.
    assert cfg.rewards["stance_feet"].func is tap_terms.tap_stance_foot_drift_cost
    assert cfg.rewards["stance_feet"].weight == -4.5
    assert cfg.rewards["motion_lift"].weight == 8.
    assert cfg.rewards["clearance"].weight == 5.
    assert original.rewards["support_slip"].weight == -.1


def test_body_corridor_allows_small_shift_but_penalizes_excess_without_saturation():
    position = torch.tensor([[.02, 0., .295]])
    term = SimpleNamespace(reference_xy=lambda: torch.zeros(1, 2))
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=position))})
    assert tap_terms.tap_body_excursion_cost(env).item() == pytest.approx(0.)
    position[:, 0] = .05
    assert tap_terms.tap_body_excursion_cost(env).item() == pytest.approx(1.)
    position[:, 0] = .08
    assert tap_terms.tap_body_excursion_cost(env).item() == pytest.approx(4.)
    position[:, :2] = torch.tensor([[0., -.05]])
    assert tap_terms.tap_body_excursion_cost(env).item() == pytest.approx(1.)


def test_body_motion_cost_penalizes_bounce_and_rocking_but_allows_static_lean():
    data = SimpleNamespace(root_link_lin_vel_b=torch.zeros(1, 3),
        root_link_ang_vel_b=torch.zeros(1, 3))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
    assert tap_terms.tap_body_motion_cost(env).item() == pytest.approx(0.)
    data.root_link_lin_vel_b[:, 2] = .10
    assert tap_terms.tap_body_motion_cost(env).item() == pytest.approx(1.)
    data.root_link_ang_vel_b[:, 0] = .5
    assert tap_terms.tap_body_motion_cost(env).item() == pytest.approx(2.)
    data.root_link_lin_vel_b[:, 2] = .20
    assert tap_terms.tap_body_motion_cost(env).item() == pytest.approx(5.)
