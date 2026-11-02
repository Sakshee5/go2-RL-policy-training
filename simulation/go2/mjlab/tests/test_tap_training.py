"""Behavior checks for front-right tap training and native evaluation."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from go2_rl_skills_v1.task_families.reference_tracking.abi import STANDING_Q
from go2_rl_skills_v1.task_families.reference_tracking.observations import reference_observation
from go2_rl_skills_v1.task_families.reference_tracking.task import ReferenceEpisode
from go2_rl_skills_v1.task_families.reference_tracking import rewards as reference_rewards
from go2_rl_skills_v1.tasks.go2 import marking, tap


def test_tap_uses_authored_duration_and_front_right_rewards():
    cfg = tap.go2_tap_env_cfg(play=True)
    action = cfg.actions["correction"]
    episode = ReferenceEpisode.load(action.reference_path, action.timing)
    assert episode.reference.duration == pytest.approx(1.9)
    assert action.timing.time_scale == 1.0
    assert cfg.episode_length_s == pytest.approx(3.15)
    assert episode.sample(.5 + .95)["phase"] == pytest.approx(.5)
    np.testing.assert_allclose(episode.sample(3.14)["reference"]["joint_positions"], STANDING_Q)
    assert "fr_joint_tracking" in cfg.rewards
    assert "rl_joint_tracking" not in cfg.rewards
    assert cfg.rewards["clearance"].params["foot_index"] == 1
    old = marking.go2_marking_env_cfg(play=True)
    assert old.episode_length_s == pytest.approx(7.7)
    assert "rl_joint_tracking" in old.rewards


def test_selected_joint_and_clearance_rewards_follow_front_right_not_rear_left():
    target = torch.zeros(1, 12)
    term = SimpleNamespace(joint_ids=torch.arange(12), foot_site_ids=torch.arange(4),
                           reference_q=lambda: target,
                           foot_heights=lambda: torch.tensor([[0., .045, 0., 0.]]))
    data = SimpleNamespace(joint_pos=target.clone(), site_pos_w=torch.full((1,4,3), .022))
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term),
                          scene={"robot": SimpleNamespace(data=data)})
    good = reference_rewards.motion_joint_tracking(env, joint_indices=(3,4,5))
    data.joint_pos[:, 3:6] = .3
    assert reference_rewards.motion_joint_tracking(env, joint_indices=(3,4,5)) < good
    assert reference_rewards.motion_joint_tracking(env) == good
    low = reference_rewards.clearance_tracking(env, foot_index=1, std=.02)
    data.site_pos_w[:, 1, 2] += .045
    assert reference_rewards.clearance_tracking(env, foot_index=1, std=.02) > low


def test_tap_steps_real_physics_with_matching_phase_and_observation():
    from mjlab.envs import ManagerBasedRlEnv
    cfg = tap.go2_tap_env_cfg(play=True)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (1,56)
        env.episode_length_buf[:] = 120
        obs = reference_observation(env, "sin_phase")
        assert obs.item() == pytest.approx(0., abs=1e-5)
        obs, *_ = env.step(torch.zeros(1,12))
        assert torch.isfinite(obs["actor"]).all()
    finally:
        env.close()


def test_native_tap_evaluation_uses_whole_short_episode_and_fr_metrics():
    from go2_rl_skills_v1.task_families.reference_tracking.evaluation import run_native_evaluation
    class Zero(torch.nn.Module):
        def forward(self, obs):
            return torch.zeros_like(obs[:, :12])
    cfg = tap.go2_tap_env_cfg(play=True)
    result = run_native_evaluation(Zero(), cfg.actions["correction"].reference_path,
        nominal_episodes=1, include_disturbances=False, env_cfg=cfg,
        timing=cfg.actions["correction"].timing, motion_foot="FR")
    assert result["motion_foot"] == "FR"
    assert "fr_joint_rmse" in result["episodes"][0]
    assert "rl_joint_rmse" not in result["episodes"][0]
    assert result["episodes"][0]["steps"] <= 158
    assert "fr_joint_rmse" in result["report"]["nominal"]
