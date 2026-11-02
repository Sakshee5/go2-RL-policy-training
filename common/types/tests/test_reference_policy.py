"""Shared playback and reference-policy validation specified before implementation."""
from dataclasses import replace
import hashlib
import numpy as np
import pytest
from go2_description import JOINT_NAMES, FOOT_NAMES, JOINT_LIMITS, marking_reference
from robot_types.reference_policy import ReferencePlaybackCfg, validate_reference_policy_metadata


def metadata():
    return dict(format_version=1, action_name="tap", playback_mode="cyclic", obs_dim=56,
      action_dim=12, observation_normalization="none", joint_names=list(JOINT_NAMES),
      foot_names=list(FOOT_NAMES), standing_q=[-.1,.9,-1.8,.1,.9,-1.8]*2,
      joint_limits=JOINT_LIMITS, kp=[20.,20.,40.]*4,kd=[1.,1.,2.]*4,
      effort_limits=[23.5,23.5,45.]*4,action_scale=.25,policy_dt=.02,
      source_duration=4.3,time_scale=1.,entry_hold_s=.5,exit_hold_s=.75,
      cycle_count=6,cycle_hold_s=.3,
      source_sha256=hashlib.sha256(marking_reference().read_bytes()).hexdigest())


def test_cyclic_clock_wraps_without_entering_a_new_episode():
    cfg=ReferencePlaybackCfg(source_duration=1.4,cycle_count=6,cycle_hold_s=.3)
    assert cfg.episode_duration_s == pytest.approx(11.45)
    assert cfg.sample(.49).active is False
    assert cfg.sample(.5).source_time == 0.
    assert cfg.sample(1.2).source_time == pytest.approx(.7)
    assert cfg.sample(1.95).active is False
    assert cfg.sample(1.95).phase == pytest.approx(1.45/1.7)
    assert cfg.sample(2.2).phase == pytest.approx(0.,abs=1e-12)
    assert cfg.sample(2.2).active
    assert cfg.sample(10.7).phase == 1.
    assert cfg.sample(10.7).active is False
    assert cfg.sample(-1.).phase == 0.


@pytest.mark.parametrize("changes",[dict(source_duration=0.),dict(time_scale=float("nan")),
 dict(entry_hold_s=-1.),dict(cycle_count=0),dict(cycle_count=1.5),dict(cycle_count=True),dict(cycle_hold_s=-.1)])
def test_clock_rejects_invalid_or_unbounded_inputs(changes):
    with pytest.raises(ValueError): ReferencePlaybackCfg(**{"source_duration":1.4,**changes})


def test_reference_metadata_validates_identity_and_content_then_exposes_timing():
    meta=metadata();provenance={"source_sha256":meta["source_sha256"]}
    result=validate_reference_policy_metadata(meta,marking_reference(),provenance)
    assert result.action_name == "tap"
    assert result.timing.cycle_count == 6
    assert result.episode_duration_s == pytest.approx(.5+6*4.6+.75)
    for key,value in (("obs_dim",50),("source_sha256","0"*64),("action_scale",.5),
      ("joint_names",list(reversed(JOINT_NAMES))),("kp",[1.]*12),
      ("source_duration",1.4),("playback_mode","unknown"),("action_name","../tap")):
        bad={**meta,key:value}
        with pytest.raises(ValueError):validate_reference_policy_metadata(bad,marking_reference(),provenance)
    with pytest.raises(ValueError):validate_reference_policy_metadata(meta,marking_reference(),{})


def test_once_metadata_cannot_claim_multiple_cycles():
    meta={**metadata(),"playback_mode":"once"}
    with pytest.raises(ValueError):validate_reference_policy_metadata(meta,marking_reference(),{"source_sha256":meta["source_sha256"]})


@pytest.mark.parametrize("count", [1, 3, 5, 10])
def test_segmented_clock_shifts_once_loops_then_returns_once(count):
    cfg = ReferencePlaybackCfg(source_duration=1.9, loop_start_s=.6, loop_end_s=1.4,
        cycle_count=count, entry_hold_s=.5, exit_hold_s=.75)
    assert cfg.cycle_duration_s == pytest.approx(.8)
    assert cfg.episode_duration_s == pytest.approx(.5 + .6 + count*.8 + .5 + .75)
    assert cfg.sample(.5+.3).source_time == pytest.approx(.3)
    for cycle in range(count):
        s = cfg.sample(1.1 + cycle*.8 + .3)
        assert s.active
        assert s.source_time == pytest.approx(.9)
        assert s.phase == pytest.approx(.3/.8)
        assert cfg.cycle_window(cycle) == pytest.approx((1.1+cycle*.8, 1.1+(cycle+1)*.8))
    exit_start = 1.1 + count*.8
    assert cfg.sample(exit_start+.2).source_time == pytest.approx(1.6)
    assert cfg.sample(exit_start+.2).active
    assert not cfg.sample(cfg.episode_duration_s-.1).active


def test_segmented_cycle_pause_keeps_the_shifted_reference_active():
    cfg = ReferencePlaybackCfg(source_duration=1.9, loop_start_s=.6, loop_end_s=1.4,
        cycle_count=3, cycle_hold_s=.2)
    pause = cfg.sample(.5+.6+.9)
    assert pause.active
    assert pause.source_time == pytest.approx(1.4)
    assert cfg.sample(.5+.6+1.).source_time == pytest.approx(.6)


@pytest.mark.parametrize("fields", [dict(loop_start_s=.6), dict(loop_end_s=1.4),
    dict(loop_start_s=1.4, loop_end_s=.6), dict(loop_start_s=-.1, loop_end_s=1.4),
    dict(loop_start_s=.6, loop_end_s=2.), dict(loop_start_s=float('nan'),loop_end_s=1.4)])
def test_segmented_clock_rejects_invalid_loop_windows(fields):
    with pytest.raises(ValueError):
        ReferencePlaybackCfg(source_duration=1.9, **fields)


@pytest.mark.parametrize("scale", [.35, .4])
def test_extended_correction_requires_its_own_adapter_version(scale):
    meta={**metadata(), 'action_scale':scale}; provenance={'source_sha256':meta['source_sha256']}
    result=validate_reference_policy_metadata(meta,marking_reference(),provenance,
        action_adapter='go2_reference_correction_v2')
    assert result.action_scale == scale
    with pytest.raises(ValueError):validate_reference_policy_metadata(meta,marking_reference(),provenance)
    with pytest.raises(ValueError):
        validate_reference_policy_metadata({**meta,'action_scale':.25},marking_reference(),provenance,
            action_adapter='go2_reference_correction_v2')
