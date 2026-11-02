"""Integration checks for the actual MJLab marking task, without training."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from go2_rl_skills_v1.task_families.reference_tracking import rewards as reference_rewards
from go2_rl_skills_v1.tasks.go2 import marking
from go2_rl_skills_v1.tasks.go2.marking import go2_marking_env_cfg


def _reward_env(term, *, foot_heights=None, gravity=None, quaternion=None, position=None, torques=None):
    data = SimpleNamespace(
        site_pos_w=torch.zeros(1, 4, 3),
        projected_gravity_b=torch.as_tensor(gravity if gravity is not None else [[0.0, 0.0, -1.0]]),
        root_link_quat_w=torch.as_tensor(quaternion if quaternion is not None else [[1.0, 0.0, 0.0, 0.0]]),
        root_link_pos_w=torch.as_tensor(position if position is not None else [[0.0, 0.0, 0.30]]),
        joint_torques=torch.as_tensor(torques if torques is not None else [[0.0] * 12]),
        actuator_force=torch.as_tensor(torques if torques is not None else [[0.0] * 12]),
        joint_effort_target=torch.zeros(1, 12),
    )
    if foot_heights is not None:
        data.site_pos_w[0, :, 2] = torch.as_tensor(foot_heights) + 0.022
    term.foot_site_ids = torch.tensor([0, 1, 2, 3])
    return SimpleNamespace(
        action_manager=SimpleNamespace(get_term=lambda _: term),
        scene={"robot": SimpleNamespace(data=data)},
    )


def test_clearance_and_body_rewards_track_the_reference_instead_of_constant_or_upright_terms():
    """Reward the authored lift and body tilt so optimization does not favor standing upright over the intended motion."""
    reference_quat = torch.tensor([[np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]], dtype=torch.float32)
    term = SimpleNamespace(
        foot_heights=lambda: torch.tensor([[0.0, 0.0, 0.18, 0.0]]),
        reference_quat=lambda: reference_quat,
    )
    matching_clearance = reference_rewards.clearance_tracking(_reward_env(term, foot_heights=[0.0, 0.0, 0.18, 0.0]))
    wrong_clearance = reference_rewards.clearance_tracking(_reward_env(term, foot_heights=[0.0, 0.0, 0.0, 0.0]))
    assert matching_clearance.item() > wrong_clearance.item()
    assert matching_clearance.item() > 0.99

    matching_body = _reward_env(term, gravity=[[0.0, -1.0, 0.0]], quaternion=reference_quat)
    upright_body = _reward_env(term, gravity=[[0.0, 0.0, -1.0]], quaternion=[[1.0, 0.0, 0.0, 0.0]])
    assert reference_rewards.body_quaternion_tracking(matching_body).item() > reference_rewards.body_quaternion_tracking(upright_body).item()
    assert reference_rewards.body_roll_tracking(matching_body).item() > reference_rewards.body_roll_tracking(upright_body).item()


def test_support_and_effort_costs_use_measured_support_and_torque_not_all_feet_or_zero_targets(monkeypatch):
    """Score intended support feet and measured effort; the lifted foot and empty torque targets must not distort training."""
    term = SimpleNamespace(
        grounded=lambda: torch.tensor([[True, True, False, True]]),
        foot_site_ids=torch.tensor([0, 1, 2, 3]),
    )
    env = _reward_env(term, torques=[[2.0] * 12])
    monkeypatch.setattr(reference_rewards.mdp, "foot_contact", lambda *_: torch.tensor([[1.0, 1.0, 0.0, 1.0]]))

    # Three intended supports all contact: the free rear-left foot must not
    # reduce this reward.  Measured torque must remain visible even if target
    # effort has not been populated by the backend.
    assert reference_rewards.support_contact_tracking(env, "feet").item() == pytest.approx(1.0)
    assert reference_rewards.effort_cost(env).item() > 0.0


def test_xy_drift_is_relative_to_the_reset_anchor_not_world_origin():
    """Measure drift from the episode start so spawning away from the origin does not incur a false penalty."""
    term = SimpleNamespace(anchor_xy=torch.tensor([[1.5, -2.0]]))
    anchored = _reward_env(term, position=[[1.5, -2.0, 0.3]])
    displaced = _reward_env(term, position=[[1.8, -2.0, 0.3]])

    assert reference_rewards.xy_drift_cost(anchored).item() == pytest.approx(0.0)
    assert reference_rewards.xy_drift_cost(displaced).item() > 0.0


def test_cpu_environment_initializes_and_steps_a_56_to_12_actor_frame():
    # ``play`` keeps this probe to a single environment. It constructs physics
    # and takes one policy step; it never creates an optimizer or starts training.
    """Step real physics through reset and clipped action feedback; training must expose the same actor contract as deployment."""
    from mjlab.envs import ManagerBasedRlEnv

    env = ManagerBasedRlEnv(go2_marking_env_cfg(play=True), device="cpu")
    try:
        observation, _ = env.reset()
        assert observation["actor"].shape == (1, 56)
        np.testing.assert_allclose(observation["actor"][0, 30:42].cpu().numpy(), 0.0)
        # At source time zero the reference orientation must be reset-yaw
        # anchored, rather than the unanchored authored identity quaternion.
        term = env.action_manager.get_term("correction")
        actual = env.scene["robot"].data.root_link_quat_w[0]
        desired = term.reference_quat()[0]
        assert torch.abs(torch.dot(actual, desired)) > 0.999
        next_observation, _, _, _, _ = env.step(torch.full((1, 12), 2.0))
        assert next_observation["actor"].shape == (1, 56)
        # The next actor frame receives the clipped correction that generated
        # this state, never an unclipped raw action or stale pre-reset action.
        np.testing.assert_allclose(next_observation["actor"][0, 30:42].cpu().numpy(), 1.0)
        assert torch.isfinite(next_observation["actor"]).all()
    finally:
        env.close()
