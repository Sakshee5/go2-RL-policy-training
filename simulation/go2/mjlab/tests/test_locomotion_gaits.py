"""Shared stage behavior and gait-specific public task configurations."""

from dataclasses import asdict

import numpy as np
import pytest

from go2_rl_skills_v1.tasks.registry import register_all_tasks
from mjlab.entity import Entity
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
    gait, offsets = "Pace", [0.0, 0.5, 0.0, 0.5]
    register_all_tasks()
    register_all_tasks()  # Discovery is idempotent.
    trot_id = f"Go2RLSkills-Go2-Locomotion-Trot-v{stage}"
    gait_id = f"Go2RLSkills-Go2-Locomotion-{gait}-v{stage}"
    assert {trot_id, gait_id} <= set(list_tasks())
    trot = load_env_cfg(trot_id, play=play)
    gait_cfg = load_env_cfg(gait_id, play=play)
    assert trot.rewards["foot_gait"].params["offset"] == [0.0, 0.5, 0.5, 0.0]
    assert gait_cfg.rewards["foot_gait"].params["offset"] == offsets
    assert gait_cfg.rewards["foot_gait"].weight == 1.5
    assert gait_cfg.rewards["foot_gait"].params["threshold"] == .5
    assert gait_cfg.rewards["body_orientation_l2"].weight == 0.
    # Normalize only the intentional gait differences; compare every other reward.
    gait_cfg.rewards["foot_gait"].params["offset"] = [0.0, 0.5, 0.5, 0.0]
    gait_cfg.rewards["foot_gait"].weight = trot.rewards["foot_gait"].weight
    gait_cfg.rewards["foot_gait"].params["threshold"] = trot.rewards["foot_gait"].params["threshold"]
    gait_cfg.rewards["body_orientation_l2"].weight = trot.rewards["body_orientation_l2"].weight
    assert _comparable(asdict(trot)) == _comparable(asdict(gait_cfg))
    trot_rl = asdict(load_rl_cfg(trot_id))
    gait_rl = asdict(load_rl_cfg(gait_id))
    assert trot_rl.pop("experiment_name") == "go2_locomotion_trot"
    assert gait_rl.pop("experiment_name") == f"go2_locomotion_{gait.lower()}"
    assert trot_rl == gait_rl
    # Editing a loaded configuration must not alter later loads or another gait.
    assert load_env_cfg(gait_id, play=play).rewards["foot_gait"].params["offset"] == offsets
    assert load_env_cfg(gait_id, play=play).rewards["foot_gait"].weight == 1.5


@pytest.mark.parametrize("stage,start", ((2, 158400), (3, 230400)))
def test_gaits_preserve_stage_counter_offsets(stage, start):
    register_all_tasks()
    cfg = load_env_cfg(f"Go2RLSkills-Go2-Locomotion-Pace-v{stage}")
    assert cfg.curriculum["speed_envelope"].params["start_step"] == start


@pytest.mark.parametrize("play", (False, True))
def test_bound_uses_the_chosen_forward_configuration_without_other_contract_changes(play):
    register_all_tasks()
    task = "Go2RLSkills-Go2-Locomotion-Bound-v1"
    assert task in list_tasks()
    assert not any(f"Go2RLSkills-Go2-Locomotion-Bound-v{stage}" in list_tasks()
                   for stage in (2, 3))
    bound = load_env_cfg(task, play=play)
    trot = load_env_cfg("Go2RLSkills-Go2-Locomotion-Trot-v1", play=play)
    gait = bound.rewards["foot_gait"]
    assert gait.weight == 6.
    assert gait.params["offset"] == [0., 0., .5, .5]
    assert gait.params["threshold"] == .4
    assert gait.params["synchronization_weight"] == 1.
    assert gait.params["period"] == .6
    assert bound.rewards["track_linear_velocity"].weight == 3.
    planar = bound.rewards["track_planar_velocity"]
    assert planar.func is bound.rewards["track_linear_velocity"].func
    assert planar.weight == 2.
    assert planar.params == {"command_name": "twist", "std": .3, "vertical_weight": 0.}
    hips = bound.rewards["hip_deviation"]
    assert hips.weight == -5.
    assert hips.params["tolerance"] == .1
    assert hips.params["asset_cfg"].joint_names == (".*_hip_joint",)
    assert bound.rewards["roll_rate"].weight == -1.
    assert "joint_power" not in bound.rewards
    assert "joint_power" in bound.metrics
    assert bound.rewards["front_rear_width"].weight == -2.
    clearance = bound.rewards["foot_shank_clearance"]
    assert clearance.weight == -2.
    assert clearance.params["clearance"] == .04
    assert clearance.params["asset_cfg"].preserve_order
    assert bound.rewards["self_contact"].weight == -2.
    sensor = next(s for s in bound.scene.sensors if s.name == "self_contact")
    assert sensor.secondary.mode == "subtree"
    assert sensor.secondary.pattern == "base_link"
    assert sensor.history_length == bound.decimation
    command = bound.commands["twist"]
    assert command.ranges.lin_vel_x == (.5, 1.)
    for name in ("lin_vel_y", "ang_vel_z", "body_pitch", "body_roll", "base_height_offset"):
        assert getattr(command.ranges, name) == (0., 0.)
    assert command.rel_standing_envs == .2
    assert bound.curriculum == {}

    # Normalize the declared bound overrides and compare the entire environment,
    # including observation/action order, gains, timing and startup randomization.
    gait.weight = trot.rewards["foot_gait"].weight
    gait.params.pop("synchronization_weight")
    gait.params["offset"] = trot.rewards["foot_gait"].params["offset"]
    gait.params["threshold"] = trot.rewards["foot_gait"].params["threshold"]
    bound.rewards["track_linear_velocity"].weight = trot.rewards["track_linear_velocity"].weight
    bound.rewards.pop("track_planar_velocity")
    bound.rewards.pop("hip_deviation")
    bound.rewards.pop("foot_shank_clearance")
    bound.rewards.pop("front_rear_width")
    bound.rewards.pop("roll_rate")
    bound.metrics.pop("joint_power")
    bound.rewards.pop("self_contact")
    bound.scene.sensors = tuple(s for s in bound.scene.sensors if s.name != "self_contact")
    bound.metrics.pop("self_contact")
    bound.metrics.pop("foot_shank_clearance")
    bound.metrics.pop("front_rear_width")
    command.ranges = trot.commands["twist"].ranges
    bound.curriculum = trot.curriculum
    bound.scene.entities["robot"].collisions = trot.scene.entities["robot"].collisions
    assert _comparable(asdict(bound)) == _comparable(asdict(trot))
    bound_rl, trot_rl = asdict(load_rl_cfg(task)), asdict(load_rl_cfg("Go2RLSkills-Go2-Locomotion-Trot-v1"))
    assert bound_rl.pop("experiment_name") == "go2_locomotion_bound"
    trot_rl.pop("experiment_name")
    assert bound_rl == trot_rl
    assert load_env_cfg(task, play=play).rewards["foot_gait"].weight == 6.


@pytest.mark.parametrize("play", (False, True))
def test_bound_training_and_play_use_the_chosen_contact_physics(play):
    cfg = load_env_cfg("Go2RLSkills-Go2-Locomotion-Bound-v1", play=play)
    model = Entity(cfg.scene.entities["robot"]).compile()
    active = model.geom_contype > 0
    assert active.sum() == 23
    np.testing.assert_array_equal(model.geom_conaffinity[active], 1)
    for leg in ("FR", "FL", "RR", "RL"):
        index = model.geom(f"{leg}_foot_collision").id
        assert model.geom_condim[index] == 6
        np.testing.assert_allclose(model.geom_friction[index], [.6, .02, .01])
        assert model.geom_solimp[index, 2] == .001
