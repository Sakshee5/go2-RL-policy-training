"""Shared stage behavior and gait-specific public task configurations."""

from dataclasses import asdict

import pytest

from go2_rl_skills_v1.tasks.registry import register_all_tasks
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg


def _comparable(value):
    # Entity factories create fresh lambdas; compare their definitions, not identity.
    if callable(value):
        return (value.__module__, value.__qualname__, getattr(value, "__code__", None))
    if isinstance(value, dict):
        return {key: _comparable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_comparable(item) for item in value)
    return value


@pytest.mark.parametrize("stage", (1, 2, 3))
@pytest.mark.parametrize("play", (False, True))
def test_gaits_share_stage_configuration(stage, play):
    register_all_tasks()
    register_all_tasks()  # Discovery is idempotent.
    trot_id = f"Go2RLSkills-Go2-Locomotion-Trot-v{stage}"
    pace_id = f"Go2RLSkills-Go2-Locomotion-Pace-v{stage}"
    assert {trot_id, pace_id} <= set(list_tasks())
    trot = load_env_cfg(trot_id, play=play)
    pace = load_env_cfg(pace_id, play=play)
    assert trot.rewards["foot_gait"].params["offset"] == [0.0, 0.5, 0.5, 0.0]
    assert pace.rewards["foot_gait"].params["offset"] == [0.0, 0.5, 0.0, 0.5]
    pace.rewards["foot_gait"].params["offset"] = [0.0, 0.5, 0.5, 0.0]
    trot_env = asdict(trot)
    pace_env = asdict(pace)
    trot_env.pop("rewards")
    pace_env.pop("rewards")
    assert _comparable(trot_env) == _comparable(pace_env)
    trot_rl = asdict(load_rl_cfg(trot_id))
    pace_rl = asdict(load_rl_cfg(pace_id))
    assert trot_rl.pop("experiment_name") == "go2_locomotion_trot"
    assert pace_rl.pop("experiment_name") == "go2_locomotion_pace"
    assert trot_rl == pace_rl
    # Editing a loaded configuration must not alter later loads or another gait.
    assert load_env_cfg(pace_id, play=play).rewards["foot_gait"].params["offset"] == [0.0, 0.5, 0.0, 0.5]


@pytest.mark.parametrize("stage,start", ((2, 158400), (3, 230400)))
def test_pace_preserves_stage_counter_offsets(stage, start):
    register_all_tasks()
    cfg = load_env_cfg(f"Go2RLSkills-Go2-Locomotion-Pace-v{stage}")
    assert cfg.curriculum["speed_envelope"].params["start_step"] == start
