"""Contract checks for the portable marking reference.

These tests intentionally create small references instead of depending on the
checked-in clip, so they cover ordering and interpolation rather than its data.
"""

from __future__ import annotations

import numpy as np
import pytest

from go2_rl_skills_v1.marking.reference import FOOT_NAMES, JOINT_NAMES, MotionReference


def _write_reference(path, **overrides):
    """Write an irregular, deliberately name-permuted valid v1 reference."""
    times = np.array([0.0, 0.3, 1.0])
    joint_names = np.asarray(JOINT_NAMES)[[3, 0, 11, 7, 1, 9, 4, 10, 2, 8, 5, 6]]
    foot_names = np.asarray(FOOT_NAMES)[[2, 0, 3, 1]]
    canonical_q = np.vstack((np.arange(12.0), np.arange(12.0) + 3.0, np.arange(12.0) + 10.0))
    source_q = canonical_q[:, [list(JOINT_NAMES).index(name) for name in joint_names]]
    data = dict(
        format_version=np.asarray(1),
        robot_id=np.asarray("go2"),
        joint_names=joint_names,
        foot_names=foot_names,
        timestamps=times,
        joint_positions=source_q,
        base_positions=np.array([[4.0, -2.0, 0.30], [5.0, -1.0, 0.40], [7.0, 1.0, 0.50]]),
        # WXYZ: identity -> 180 degrees around +Z.  The middle sample makes
        # shortest-arc SLERP distinguishable from component interpolation.
        base_quaternions_wxyz=np.array(
            [[1.0, 0.0, 0.0, 0.0], [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], [0.0, 0.0, 0.0, 1.0]]
        ),
        grounded=np.array([[True, True, False, True], [True, False, True, True], [True, True, True, False]])[:, [2, 0, 3, 1]],
        foot_height_errors=np.arange(12.0).reshape(3, 4)[:, [2, 0, 3, 1]],
        contact_satisfied=np.array([[True, False, True, True], [True, True, False, True], [False, True, True, True]])[:, [2, 0, 3, 1]],
        solver_success=np.array([True, False, True]),
        pinned=np.array([[False, True, False, False], [True, False, False, True], [False, False, True, False]])[:, [2, 0, 3, 1]],
        pin_position_errors=np.arange(12.0).reshape(3, 4)[:, [2, 0, 3, 1]],
    )
    data.update(overrides)
    np.savez(path, **data)
    return data, canonical_q


def test_load_maps_named_permutations_and_exposes_canonical_names(tmp_path):
    """Load permuted joint and foot names into canonical order so motion targets reach the intended motors."""
    path = tmp_path / "permuted.npz"
    _, canonical_q = _write_reference(path)

    reference = MotionReference.load(path)
    result = reference.sample(np.array([0.0, 1.0]))

    assert reference.joint_names == tuple(JOINT_NAMES)
    assert reference.foot_names == tuple(FOOT_NAMES)
    np.testing.assert_allclose(result["joint_positions"], canonical_q[[0, 2]])
    assert result["grounded"].dtype == np.bool_
    np.testing.assert_array_equal(result["grounded"][0], [True, True, False, True])


def test_irregular_linear_sampling_slerp_and_discrete_semantics(tmp_path):
    """Sample irregular timestamps with rotational interpolation and discrete contacts; playback must not invent pinned support."""
    path = tmp_path / "irregular.npz"
    _, canonical_q = _write_reference(path)
    reference = MotionReference.load(path)

    sampled = reference.sample(np.array([0.15, 0.30, 0.65]))
    # 0.15 is half of the actual 0.3 s first interval, not half a sample index.
    np.testing.assert_allclose(sampled["joint_positions"][0], (canonical_q[0] + canonical_q[1]) / 2)
    # At the middle 0.3 s sample exact boolean values are preserved.
    np.testing.assert_array_equal(sampled["grounded"][1], [True, False, True, True])
    np.testing.assert_array_equal(sampled["contact_satisfied"][1], [True, True, False, True])
    # Between samples contact/ground intent is conjunction; pins never propagate.
    np.testing.assert_array_equal(sampled["grounded"][2], [True, False, True, False])
    np.testing.assert_array_equal(sampled["contact_satisfied"][2], [False, True, False, True])
    assert not sampled["pinned"][2].any()
    np.testing.assert_array_equal(sampled["pin_position_errors"][2], np.zeros(4))
    # WXYZ shortest-arc SLERP from 0 to 90 degrees gives 45 degrees at 0.15 s.
    np.testing.assert_allclose(sampled["base_quaternions_wxyz"][0], [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)], atol=1e-7)


def test_resampling_includes_the_exact_final_endpoint_without_duplicate(tmp_path):
    """Keep the authored final pose when the control period does not divide the clip duration."""
    path = tmp_path / "reference.npz"
    _write_reference(path)

    sampled = MotionReference.load(path).resample(0.3)

    np.testing.assert_allclose(sampled["timestamps"], [0.0, 0.3, 0.6, 0.9, 1.0])
    np.testing.assert_allclose(sampled["joint_positions"][-1], np.arange(12.0) + 10.0)


@pytest.mark.parametrize(
    "override",
    [
        {"timestamps": np.array([0.0, 0.3, 0.3])},
        {"joint_names": np.asarray(JOINT_NAMES[:-1] + ("wrong",))},
        {"foot_names": np.asarray(("FL", "FR", "RL", "RL"))},
        {"base_quaternions_wxyz": np.tile([2.0, 0.0, 0.0, 0.0], (3, 1))},
        {"joint_positions": np.full((3, 12), np.nan)},
        {"pinned": None},
    ],
)
def test_load_rejects_malformed_or_partial_optional_data(tmp_path, override):
    """Reject invalid names, times, rotations and partial pin data before malformed references reach policy observations."""
    path = tmp_path / "bad.npz"
    data, _ = _write_reference(path)
    data.update(override)
    # ``None`` means the key is deliberately missing, modelling partial pin data.
    data = {key: value for key, value in data.items() if value is not None}
    np.savez(path, **data)

    with pytest.raises((ValueError, KeyError)):
        MotionReference.load(path)


def test_both_pin_arrays_may_be_absent_and_are_reported_as_false_zero(tmp_path):
    """Load older clips without pin metadata as unpinned, preserving compatibility without inventing constraints."""
    path = tmp_path / "no-pins.npz"
    data, _ = _write_reference(path)
    data.pop("pinned")
    data.pop("pin_position_errors")
    np.savez(path, **data)

    sampled = MotionReference.load(path).sample(0.0)

    np.testing.assert_array_equal(sampled["pinned"], np.zeros(4, dtype=bool))
    np.testing.assert_allclose(sampled["pin_position_errors"], np.zeros(4))
