"""Saved training timing must drive exports; specified before loader implementation."""
import pytest
import yaml
from go2_rl_skills_v1.task_families.reference_tracking.export import load_reference_timing


def test_export_timing_reads_saved_correction_schedule_without_importing_callbacks(tmp_path):
    p=tmp_path/'env.yaml'
    p.write_text("""actions:
  correction:
    timing:
      source_duration: 1.4
      time_scale: 1.0
      entry_hold_s: 0.5
      exit_hold_s: 0.75
      cycle_count: 6
      cycle_hold_s: 0.3
events:
  reset:
    func: !!python/name:does.not.exist ''
extra: !!python/tuple [1, 2]
""")
    result=load_reference_timing(p)
    assert result.cycle_count == 6
    assert result.episode_duration_s == pytest.approx(11.45)


def test_export_timing_rejects_missing_schedule_and_executable_yaml(tmp_path):
    p=tmp_path/'env.yaml';p.write_text('actions: {}')
    with pytest.raises(ValueError):load_reference_timing(p)
    p.write_text("!!python/object/apply:os.system ['false']")
    with pytest.raises(yaml.constructor.ConstructorError):load_reference_timing(p)


def test_export_timing_ignores_serialized_viewer_enums_outside_the_schedule(tmp_path):
    p=tmp_path/'env.yaml'
    p.write_text("""actions:
  correction:
    timing:
      source_duration: 4.3
      time_scale: 1.5
      entry_hold_s: 0.5
      exit_hold_s: 0.75
viewer:
  origin_type: !!python/object/apply:mjlab.viewer.viewer_config.OriginType [asset_body]
""")
    assert load_reference_timing(p).episode_duration_s == pytest.approx(7.7)


def test_export_timing_ignores_non_clock_training_fields(tmp_path):
    p=tmp_path/'env.yaml'
    p.write_text("""actions:
  correction:
    timing:
      source_duration: 4.3
      time_scale: 1.5
      entry_hold_s: 0.5
      exit_hold_s: 0.75
      foot_friction: !!python/tuple [0.6, 0.005, 0.0001]
""")
    assert load_reference_timing(p).episode_duration_s == pytest.approx(7.7)


def test_saved_segmented_clock_is_preserved_for_export(tmp_path):
    p=tmp_path/'env.yaml'
    p.write_text("actions:\n  correction:\n    timing:\n      source_duration: 1.9\n      time_scale: 1.0\n      entry_hold_s: 0.5\n      exit_hold_s: 0.75\n      cycle_count: 10\n      loop_start_s: 0.6\n      loop_end_s: 1.4\n")
    timing=load_reference_timing(p)
    assert timing.loop_start_s == .6
    assert timing.loop_end_s == 1.4
    assert timing.episode_duration_s == pytest.approx(10.35)


def test_export_reads_saved_scale_and_rejects_missing_scale(tmp_path):
    from go2_rl_skills_v1.task_families.reference_tracking.export import load_reference_action_scale
    p=tmp_path/'env.yaml'
    p.write_text('actions:\n  correction:\n    action_scale: 0.35\nextra: !!python/name:does.not.exist ""\n')
    assert load_reference_action_scale(p)==.35
    p.write_text('actions:\n  correction:\n    action_scale: 0.4\n')
    assert load_reference_action_scale(p)==.4
    p.write_text('actions:\n  correction:\n    timing: {}\n')
    with pytest.raises(ValueError):load_reference_action_scale(p)
    p.write_text('actions:\n  correction:\n    action_scale: 0.5\n')
    with pytest.raises(ValueError):load_reference_action_scale(p)


def test_export_requires_explicit_saved_action_scale(tmp_path):
    from go2_rl_skills_v1.task_families.reference_tracking.export import load_reference_action_scale
    config = tmp_path / "env.yaml"
    config.write_text("actions:\n  correction:\n    timing: {}\n")
    with pytest.raises(ValueError, match="configuration"):
        load_reference_action_scale(config)
