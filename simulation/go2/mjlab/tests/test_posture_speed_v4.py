from types import SimpleNamespace

from go2_rl_skills_v1.tasks import register_all_tasks
from mjlab.tasks.registry import list_tasks, load_env_cfg
from go2_rl_skills_v1.tasks.go2.posture_terms import (
    VelocityPostureCommandCfg,
    velocity_posture_commands,
)
from go2_rl_skills_v1.tasks.go2.posture_flat import (
    POSTURE_SPEED_V4_TASK_ID,
    POSTURE_SPEED_V5_TASK_ID,
    posture_speed_v4_env_cfg,
    posture_speed_v5_env_cfg,
)


def test_repeated_registration_preserves_available_tasks_and_v5_configuration():
    registered = list_tasks()
    original = load_env_cfg(POSTURE_SPEED_V5_TASK_ID)
    register_all_tasks()
    register_all_tasks()
    assert list_tasks() == registered
    assert load_env_cfg(POSTURE_SPEED_V5_TASK_ID).commands["twist"].ranges == original.commands["twist"].ranges


def test_speed_v4_starts_with_existing_safe_forward_ceiling_then_curriculums_to_two_mps():
    cfg = posture_speed_v4_env_cfg()

    assert POSTURE_SPEED_V4_TASK_ID == "Go2RLSkills-Go2-Posture-Speed-v4"
    assert cfg.commands["twist"].ranges.lin_vel_x == (-0.75, 1.0)
    assert "command_vel" not in cfg.curriculum
    assert cfg.rewards["body_orientation_l2"].weight == 0.0
    assert cfg.rewards["track_linear_velocity"].weight == 2.0
    stages = cfg.curriculum["speed_envelope"].params["stages"]
    assert [stage["lin_vel_x"] for stage in stages] == [(-0.75, 1.0), (-0.75, 1.5), (-0.75, 2.0)]
    assert stages[0]["body_pitch"] == (-0.10, 0.10)
    assert stages[-1]["body_pitch"] == (0.0, 0.0)



def test_speed_v5_keeps_meaningful_pitch_roll_and_height_at_two_mps():
    cfg = posture_speed_v5_env_cfg()

    assert POSTURE_SPEED_V5_TASK_ID == "Go2RLSkills-Go2-Posture-Speed-v5"
    stages = cfg.curriculum["speed_envelope"].params["stages"]
    assert cfg.curriculum["speed_envelope"].params["start_step"] == 230_400
    assert stages[-1]["lin_vel_x"] == (-0.75, 2.0)
    assert stages[-1]["body_pitch"] == (-0.15, 0.15)
    assert stages[-1]["body_roll"] == (-0.10, 0.10)
    assert stages[-1]["base_height_offset"] == (-0.03, 0.03)


def test_speed_curriculum_offsets_restored_warm_start_counter():
    command = SimpleNamespace(
        cfg=SimpleNamespace(
            ranges=SimpleNamespace(
                lin_vel_x=(-0.75, 1.0),
                lin_vel_y=(-0.4, 0.4),
                ang_vel_z=(-0.75, 0.75),
                body_pitch=(-0.3, 0.3),
                body_roll=(-0.2, 0.2),
                base_height_offset=(-0.06, 0.06),
            ),
            rel_standing_envs=0.1,
        )
    )
    env = SimpleNamespace(
        common_step_counter=158_400,
        command_manager=SimpleNamespace(get_term=lambda _: command),
    )
    stages = [
        {"step": 0, "lin_vel_x": (-0.75, 1.0)},
        {"step": 14_400, "lin_vel_x": (-0.75, 1.5)},
    ]

    velocity_posture_commands(env, None, "twist", stages, start_step=158_400)
    assert command.cfg.ranges.lin_vel_x == (-0.75, 1.0)
    env.common_step_counter = 172_800
    velocity_posture_commands(env, None, "twist", stages, start_step=158_400)
    assert command.cfg.ranges.lin_vel_x == (-0.75, 1.5)
