"""Integration checks for the actual MJLab marking task, without training."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from go2_rl_skills_v1.assets.robots import get_go2_robot_cfg
from go2_rl_skills_v1.tasks.go2 import marking
from go2_rl_skills_v1.tasks.go2.marking import go2_marking_env_cfg


def test_marking_task_config_has_frozen_actor_contact_rewards_and_terminations():
    cfg = go2_marking_env_cfg()
    actor = cfg.observations["actor"]

    assert tuple(actor.terms) == (
        "gyro", "gravity", "q_error", "dq", "previous_action",
        "sin_phase", "cos_phase", "reference_delta",
    )
    assert actor.concatenate_terms and not actor.enable_corruption
    # The integration probe below verifies this is exactly one 56-value frame,
    # with no past-frame expansion regardless of MJLab's internal marker.
    assert actor.history_length in (0, 1)
    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep == pytest.approx(0.005)
    assert cfg.episode_length_s == pytest.approx(7.70)
    assert set(cfg.rewards) >= {
        "rl_joint_tracking", "other_joint_tracking", "body_roll", "body_quaternion",
        "clearance", "support_contact", "support_slip", "xy_drift", "action_rate",
        "effort", "joint_limits",
    }
    assert set(cfg.terminations) >= {"time_out", "fell", "nonfoot_contact"}

    robot = cfg.scene.entities["robot"]
    actuators = tuple(robot.articulation.actuators)
    assert [(item.stiffness, item.damping, item.effort_limit) for item in actuators] == [
        (20.0, 1.0, 23.5), (20.0, 1.0, 23.5), (40.0, 2.0, 45.0)
    ]
    # The nominal task inherits walking training's asset and contact solver
    # exactly. Deployment's .4/condim6/.001 settings must never leak here.
    inherited = get_go2_robot_cfg().collisions[0]
    collision = robot.collisions[0]
    assert collision.condim == inherited.condim
    assert collision.priority == inherited.priority
    assert collision.friction == inherited.friction
    assert collision.solimp == inherited.solimp


def test_robust_config_exposes_randomization_ranges_without_changing_nominal_contact():
    nominal = go2_marking_env_cfg(robust=False)
    robust = go2_marking_env_cfg(robust=True)

    inherited = get_go2_robot_cfg().collisions[0]
    assert nominal.scene.entities["robot"].collisions[0].friction == inherited.friction
    assert nominal.scene.entities["robot"].collisions[0].condim == inherited.condim
    assert nominal.scene.entities["robot"].collisions[0].solimp == inherited.solimp
    # Robustness must involve explicit reset/event randomization, not mutation
    # of the shared nominal physics/robot configuration.
    assert set(robust.events) >= {"robust_encoder_bias", "robust_base_com", "robust_velocity_kick"}
    assert robust.events["robust_encoder_bias"].params["bias_range"] == (-0.005, 0.005)
    assert robust.events["robust_base_com"].params["ranges"] == {
        0: (-0.005, 0.005), 1: (-0.005, 0.005), 2: (-0.003, 0.003)
    }
    assert robust.events["robust_velocity_kick"].interval_range_s == (2.0, 4.0)
    assert robust.events["robust_velocity_kick"].params["velocity_range"]["x"] == (-0.10, 0.10)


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
    term._foot_site_ids = torch.tensor([0, 1, 2, 3])
    return SimpleNamespace(
        action_manager=SimpleNamespace(get_term=lambda _: term),
        scene={"robot": SimpleNamespace(data=data)},
    )


def test_clearance_and_body_rewards_track_the_reference_instead_of_constant_or_upright_terms():
    reference_quat = torch.tensor([[np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]], dtype=torch.float32)
    term = SimpleNamespace(
        foot_heights=lambda: torch.tensor([[0.0, 0.0, 0.18, 0.0]]),
        reference_quat=lambda: reference_quat,
    )
    matching_clearance = marking.clearance_tracking(_reward_env(term, foot_heights=[0.0, 0.0, 0.18, 0.0]))
    wrong_clearance = marking.clearance_tracking(_reward_env(term, foot_heights=[0.0, 0.0, 0.0, 0.0]))
    assert matching_clearance.item() > wrong_clearance.item()
    assert matching_clearance.item() > 0.99

    matching_body = _reward_env(term, gravity=[[0.0, -1.0, 0.0]], quaternion=reference_quat)
    upright_body = _reward_env(term, gravity=[[0.0, 0.0, -1.0]], quaternion=[[1.0, 0.0, 0.0, 0.0]])
    assert marking.body_quaternion_tracking(matching_body).item() > marking.body_quaternion_tracking(upright_body).item()
    assert marking.body_roll_tracking(matching_body).item() > marking.body_roll_tracking(upright_body).item()


def test_encoder_bias_affects_only_actor_q_error_not_reference_or_position_target():
    reference = torch.tensor([[-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8]])
    correction = SimpleNamespace(
        _joint_ids=torch.arange(12),
        previous_action=torch.zeros(1, 12),
        reference_q=lambda: reference,
    )
    data = SimpleNamespace(
        root_link_ang_vel_b=torch.zeros(1, 3),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
        joint_pos=torch.zeros(1, 12),
        joint_pos_biased=torch.full((1, 12), 0.003),
        joint_vel=torch.zeros(1, 12),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        action_manager=SimpleNamespace(get_term=lambda _: correction),
        episode_length_buf=torch.zeros(1), step_dt=0.02, device="cpu",
    )
    q_error = marking.marking_observation(env, "q_error")
    np.testing.assert_allclose(q_error.numpy(), (0.003 - reference).numpy())
    np.testing.assert_allclose(correction.reference_q().numpy(), reference.numpy())

    captured = {}
    action = object.__new__(marking.MarkingCorrectionAction)
    action._raw = torch.zeros(1, 12)
    action._joint_ids = torch.arange(12)
    action._env = SimpleNamespace(device="cpu")
    action.reference_q = lambda: reference
    action.robot = SimpleNamespace(set_joint_position_target=lambda target, joint_ids: captured.update(target=target, joint_ids=joint_ids))
    action.apply_actions()
    np.testing.assert_allclose(captured["target"].numpy(), reference.numpy())


def test_support_and_effort_costs_use_measured_support_and_torque_not_all_feet_or_zero_targets(monkeypatch):
    term = SimpleNamespace(
        grounded=lambda: torch.tensor([[True, True, False, True]]),
        _foot_site_ids=torch.tensor([0, 1, 2, 3]),
    )
    env = _reward_env(term, torques=[[2.0] * 12])
    monkeypatch.setattr(marking.mdp, "foot_contact", lambda *_: torch.tensor([[1.0, 1.0, 0.0, 1.0]]))

    # Three intended supports all contact: the free rear-left foot must not
    # reduce this reward.  Measured torque must remain visible even if target
    # effort has not been populated by the backend.
    assert marking.support_contact_tracking(env, "feet").item() == pytest.approx(1.0)
    assert marking.effort_cost(env).item() > 0.0


def test_xy_drift_is_relative_to_the_reset_anchor_not_world_origin():
    term = SimpleNamespace(anchor_xy=torch.tensor([[1.5, -2.0]]))
    anchored = _reward_env(term, position=[[1.5, -2.0, 0.3]])
    displaced = _reward_env(term, position=[[1.8, -2.0, 0.3]])

    assert marking.xy_drift_cost(anchored).item() == pytest.approx(0.0)
    assert marking.xy_drift_cost(displaced).item() > 0.0


def test_cpu_environment_initializes_and_steps_a_56_to_12_actor_frame():
    # ``play`` keeps this probe to a single environment. It constructs physics
    # and takes one policy step; it never creates an optimizer or starts training.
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
