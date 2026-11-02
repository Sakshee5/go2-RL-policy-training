"""Bounded native-evaluator checks; these do not train a policy."""

from __future__ import annotations

from go2_description import marking_reference
from go2_rl_skills_v1.tasks.go2.marking import go2_marking_env_cfg

import torch

from go2_rl_skills_v1.task_families.reference_tracking.evaluation import run_native_evaluation


REFERENCE = marking_reference()


class ZeroCorrection(torch.nn.Module):
    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(observation[:, :12])


class InvalidActor(torch.nn.Module):
    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return observation[:, :11]


def test_failed_before_lift_uses_full_source_clearance_peak_and_keeps_metrics_finite():
    """Evaluate an early fall against the full intended lift; truncation must not inflate reported motion quality."""
    result = run_native_evaluation(ZeroCorrection(), REFERENCE, env_cfg=go2_marking_env_cfg(play=True), nominal_episodes=1, include_disturbances=False)
    row = result["episodes"][0]

    assert row["steps"] < round(7.70 / .02)
    assert not row["completed"]
    # The denominator is the full source lift peak, not the truncated samples
    # before failure (which would manufacture a very large ratio).
    assert 0.0 <= row["clearance_ratio"] < 0.1
    assert all(torch.isfinite(torch.tensor(row[key])) for key in (
        "roll_rmse", "rl_joint_rmse", "clearance_ratio", "height_rmse",
        "support_slip_rms", "xy_drift", "return_stance_joint_rmse",
        "return_gyro_norm", "return_joint_speed_rms", "effort_saturation_fraction",
    ))


def test_unrun_force_cases_are_explicitly_reported_without_robustness_claim():
    """Report zero applied impulse when inference fails before a push; untested disturbances must not appear completed."""
    result = run_native_evaluation(InvalidActor(), REFERENCE, env_cfg=go2_marking_env_cfg(play=True), nominal_episodes=0, include_disturbances=True)

    assert result["episodes"]
    for row in result["episodes"]:
        push = row["push"]
        assert row["nan"] and row["steps"] == 0
        assert push["applied_duration_s"] == 0.0
        assert push["applied_impulse_ns"] == 0.0
