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


@pytest.mark.parametrize("stage", (1, 2, 3))
@pytest.mark.parametrize("play", (False, True))
def test_pronk_configuration(stage, play):
    register_all_tasks()
    task = f"Go2RLSkills-Go2-Locomotion-Pronk-v{stage}"
    cfg = load_env_cfg(task, play=play)
    gait = cfg.rewards["foot_gait"]
    assert gait.params["offset"] == [0.0] * 4
    assert gait.params["require_all_feet"] is True
    assert gait.weight == (4.0 if stage == 3 and not play else 2.0)
    assert cfg.rewards["track_linear_velocity"].params["std"] == (0.35 if stage == 3 and not play else 0.5)
    assert gait.params["threshold"] == 0.65
    assert gait.params["period"] == cfg.observations["actor"].terms["phase"].params["period"]
    assert cfg.rewards["track_linear_velocity"].params["vertical_weight"] == 0.0
    assert cfg.rewards["track_posture"].params["height_scale"] == 15.0
    assert cfg.rewards["soft_landing"].weight == (-0.004 if stage == 3 and not play else -0.0025)
    assert cfg.rewards["track_linear_velocity"].weight == (1.0 if play or stage == 1 else 3.0 if stage == 3 else 2.0)
    assert cfg.rewards["soft_landing"].params["force_threshold"] == 150.0
    assert load_rl_cfg(task).wandb_project == "go2-pronk"
    assert load_rl_cfg(task).experiment_name == "go2_locomotion_pronk"


def test_pronk_contact_schedule_and_standing_gate():
    from types import SimpleNamespace
    import torch
    from go2_rl_skills_v1.task_families.locomotion.mdp.rewards import feet_gait

    # Stance, flight, partial stance, partial flight, incorrect contact, standing.
    contact = torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 1, 0],
                            [0, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]])
    command = torch.zeros(6, 6)
    command[:5, 0] = 0.5
    env = SimpleNamespace(
        scene={"feet": SimpleNamespace(data=SimpleNamespace(current_contact_time=contact))},
        episode_length_buf=torch.tensor([0, 45, 0, 45, 45, 0]),
        step_dt=0.01, device="cpu",
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    params = dict(period=0.6, offset=[0.0] * 4, threshold=0.65,
                  command_threshold=0.1, command_name="twist", sensor_name="feet")
    assert feet_gait(env, **params, require_all_feet=True).tolist() == [1, 1, 0, 0, 0, 0]
    assert feet_gait(env, **params).tolist() == [1, 1, 0.5, 0.75, 0, 0]


def test_pronk_velocity_tracking_allows_vertical_bounce():
    from types import SimpleNamespace
    import torch
    from go2_rl_skills_v1.task_families.locomotion.mdp.rewards import track_linear_velocity

    command = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(
            root_link_lin_vel_b=torch.tensor([[0.5, 0.0, 1.0], [0.0, 0.0, 1.0]])))},
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    pronk = track_linear_velocity(env, std=0.5, command_name="twist", vertical_weight=0.0)
    baseline = track_linear_velocity(env, std=0.5, command_name="twist")
    assert pronk[0] == 1
    assert pronk[1] < pronk[0]
    assert torch.all(baseline < pronk)


def test_gait_can_select_its_own_wandb_project():
    from go2_rl_skills_v1.tasks.go2.locomotion import Gait, locomotion_rl_cfg
    from go2_rl_skills_v1.tasks.go2.locomotion_rewards import trot_rewards

    gait = Gait("Custom", trot_rewards, (0.0,) * 4, wandb_project="custom-gait")
    assert locomotion_rl_cfg(gait).wandb_project == "custom-gait"


def test_landing_penalty_catches_force_spikes_after_touchdown():
    from types import SimpleNamespace
    import torch
    from go2_rl_skills_v1.task_families.locomotion.mdp.rewards import soft_landing

    forces = torch.zeros(3, 4, 3)
    forces[0, :, 2] = 40.0   # Normal support should have no excess-force cost.
    forces[1, 0, 2] = 200.0  # Spike after touchdown must still be penalized.
    forces[2, 0, 2] = 200.0  # Standing gate preserves existing behavior.
    command = torch.zeros(3, 6)
    command[:2, 0] = 0.5
    sensor = SimpleNamespace(
        data=SimpleNamespace(force=forces),
        compute_first_contact=lambda dt: torch.zeros(3, 4, dtype=torch.bool),
    )
    env = SimpleNamespace(scene={"feet": sensor}, step_dt=0.02, extras={"log": {}},
                          command_manager=SimpleNamespace(get_command=lambda _: command))
    assert soft_landing(env, "feet", "twist").tolist() == [0.0, 0.0, 0.0]
    assert soft_landing(env, "feet", "twist", force_threshold=150.0).tolist() == [0.0, 50.0, 0.0]
    assert env.extras["log"]["Metrics/foot_force_step_max"] == 200.0
    assert "Metrics/foot_force_0_mean" in env.extras["log"]
    sensor.compute_first_contact = lambda dt: torch.ones(3, 4, dtype=torch.bool)
    assert soft_landing(env, "feet", "twist").tolist() == [160.0, 200.0, 0.0]
