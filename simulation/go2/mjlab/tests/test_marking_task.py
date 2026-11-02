"""CPU-only contract checks for marking episode timing, reset, and reporting."""

from __future__ import annotations

import math
from go2_description import marking_reference
from robot_types.reference_policy import ReferencePlaybackCfg

import numpy as np
import pytest

from go2_rl_skills_v1.task_families.reference_tracking.abi import STANDING_Q
from go2_rl_skills_v1.task_families.reference_tracking.evaluation import evaluate_episodes
from go2_rl_skills_v1.task_families.reference_tracking.task import ReferenceEpisode


REFERENCE = marking_reference()


def test_full_episode_schedule_holds_scales_reference_and_completes_after_exit():
    """Check entry, slowed playback and exit hold as one episode so completion cannot precede the return to stance."""
    episode = ReferenceEpisode.load(REFERENCE, ReferencePlaybackCfg(source_duration=4.3, time_scale=1.5))

    entry = episode.sample(0.499999)
    start = episode.sample(0.5)
    midpoint = episode.sample(0.5 + 6.45 / 2)
    exit_hold = episode.sample(6.95)
    final = episode.sample(7.70)

    np.testing.assert_allclose(entry["reference"]["joint_positions"], STANDING_Q)
    assert start["phase"] == 0.0 and start["source_time"] == 0.0
    assert midpoint["phase"] == pytest.approx(0.5)
    assert midpoint["source_time"] == pytest.approx(2.15)
    np.testing.assert_allclose(exit_hold["reference"]["joint_positions"], STANDING_Q)
    assert not exit_hold["done"]
    assert final["done"]


def test_reset_is_independent_and_anchor_maps_source_base_position_and_heading():
    """Reset history and re-anchor the motion to the robot; prior episodes must not leak corrections or world position."""
    episode = ReferenceEpisode.load(REFERENCE, ReferencePlaybackCfg(source_duration=4.3, time_scale=1.5))
    episode.previous_action[:] = 0.8
    episode.reset(anchor_xy=(1.25, -0.50), anchor_heading=math.pi / 2)

    sample = episode.sample(0.5)

    np.testing.assert_allclose(sample["previous_action"], 0.0)
    np.testing.assert_allclose(sample["reference"]["base_positions"], [1.25, -0.50, 0.2950170115306321])
    np.testing.assert_allclose(
        sample["reference"]["base_quaternions_wxyz"],
        [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)],
        atol=1e-6,
    )
    # A subsequent reset must not retain correction or the prior episode's anchor.
    episode.previous_action[:] = -0.5
    episode.reset()
    clean = episode.sample(0.5)
    np.testing.assert_allclose(clean["previous_action"], 0.0)
    np.testing.assert_allclose(clean["reference"]["base_positions"][:2], [0.0, 0.0])


def _good_episode(*, disturbed: bool, completed: bool = True) -> dict[str, float | bool]:
    return {
        "disturbed": disturbed,
        "completed": completed,
        "roll_rmse": 0.10,
        "rl_joint_rmse": 0.10,
        "clearance_ratio": 0.80,
        "height_rmse": 0.02,
        "support_slip_rms": 0.05,
        "xy_drift": 0.10,
        "return_stance_joint_rmse": 0.05,
        "return_gyro_norm": 0.10,
        "return_joint_speed_rms": 0.20,
        "effort_saturation_fraction": 0.01,
    }


def test_evaluation_uses_whole_episode_records_and_keeps_nominal_disturbed_separate():
    """Keep nominal and disturbed completion rates separate so easy episodes cannot hide disturbance failures."""
    nominal = [_good_episode(disturbed=False, completed=index < 19) for index in range(20)]
    disturbed = [_good_episode(disturbed=True) for _ in range(8)] + [_good_episode(disturbed=True, completed=False) for _ in range(2)]
    reports = evaluate_episodes(nominal + disturbed)

    assert reports["nominal"]["episodes"] == 20
    assert reports["nominal"]["completion_rate"] == 0.95
    assert reports["nominal"]["accepted"]
    assert reports["disturbed"]["episodes"] == 10
    assert reports["disturbed"]["completion_rate"] == 0.80
    assert reports["disturbed"]["accepted"]


def test_evaluation_reports_rejected_nonfinite_fall_and_hard_limit_episodes():
    """Reject falls, invalid metrics and hard-limit excursions rather than accepting a numerically corrupted rollout."""
    rejected = _good_episode(disturbed=False)
    rejected.update({"fell": True, "hard_limit_excursion": True, "height_rmse": float("nan")})
    reports = evaluate_episodes([rejected])

    nominal = reports["nominal"]
    assert nominal["episodes"] == 1
    assert nominal["rejected_episodes"] == 1
    assert nominal["rejected_indices"] == [0]
    assert not nominal["gates"]["no_rejected"]
    assert not nominal["accepted"]


def test_evaluation_does_not_accept_incomplete_metric_rows():
    """A completion flag alone cannot certify a rollout when required measurements are missing."""
    report = evaluate_episodes([{"disturbed": False, "completed": True}])["nominal"]

    assert report["roll_rmse"] is None or np.isnan(report["roll_rmse"])
    assert not report["accepted"]
    assert not report["gates"]["roll_rmse"]
