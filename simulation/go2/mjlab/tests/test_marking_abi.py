"""Pure NumPy ABI checks shared by training and deployment."""

from __future__ import annotations

import numpy as np

from go2_rl_skills_v1.marking.abi import (
    ACTION_SCALE,
    JOINT_LOWER,
    JOINT_UPPER,
    STANDING_Q,
    action_targets,
    build_observation,
)


def test_observation_has_frozen_56_float32_layout_and_no_hidden_fields():
    gyro = np.array([1.0, 2.0, 3.0])
    gravity = np.array([-1.0, -2.0, -3.0])
    q = np.arange(12.0)
    dq = np.arange(12.0) + 20.0
    previous_action = np.linspace(-2.0, 2.0, 12)
    reference_q = np.arange(12.0) + 0.5

    observation = build_observation(gyro, gravity, q, dq, previous_action, reference_q, 0.25)

    assert observation.shape == (56,)
    assert observation.dtype == np.float32
    expected = np.concatenate(
        (gyro, gravity, q - reference_q, dq * 0.05, np.clip(previous_action, -1, 1), [1.0, 0.0], reference_q - STANDING_Q)
    ).astype(np.float32)
    np.testing.assert_allclose(observation, expected, atol=1e-6)


def test_action_targets_clip_normalized_action_then_hard_joint_ranges():
    reference_q = np.asarray(STANDING_Q, dtype=np.float64)
    action = np.array([10, -10, 0, -10, 10, 0, 10, -10, 0, -10, 10, 0], dtype=np.float64)

    target = action_targets(action, reference_q)

    assert target.shape == (12,)
    assert target.dtype == np.float32
    expected = np.clip(reference_q + ACTION_SCALE * np.clip(action, -1, 1), JOINT_LOWER, JOINT_UPPER)
    np.testing.assert_allclose(target, expected.astype(np.float32))
    assert np.all(target >= JOINT_LOWER)
    assert np.all(target <= JOINT_UPPER)


def test_abi_preserves_batch_dimension_for_actor_use():
    batch = 3
    observation = build_observation(
        np.zeros((batch, 3)), np.zeros((batch, 3)), np.zeros((batch, 12)), np.zeros((batch, 12)), np.zeros((batch, 12)), np.zeros((batch, 12)), np.array([0, .25, .5])
    )
    targets = action_targets(np.zeros((batch, 12)), np.tile(STANDING_Q, (batch, 1)))

    assert observation.shape == (batch, 56)
    assert targets.shape == (batch, 12)
