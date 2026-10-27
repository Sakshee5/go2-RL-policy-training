"""Shared staged locomotion tasks, parameterized by gait."""

from __future__ import annotations

from dataclasses import dataclass


from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.registry import list_tasks, register_mjlab_task

from go2_rl_skills_v1.task_families.locomotion.config.go2.env_cfgs import (
    unitree_go2_flat_env_cfg,
)
from go2_rl_skills_v1.task_families.locomotion.config.go2.rl_cfg import (
    unitree_go2_ppo_runner_cfg,
)
from go2_rl_skills_v1.task_families.locomotion.rl import VelocityOnPolicyRunner

from .locomotion_terms import (
    VelocityPostureCommandCfg,
    phase_from_velocity_command,
    track_body_posture,
    velocity_posture_commands,
)


@dataclass(frozen=True)
class Gait:
    name: str
    # Contact sensor order: FR, FL, RR, RL.
    offsets: tuple[float, float, float, float]

    @property
    def experiment_name(self) -> str:
        return f"go2_locomotion_{self.name.lower()}"

    def task_id(self, stage: int) -> str:
        return f"Go2RLSkills-Go2-Locomotion-{self.name}-v{stage}"


TROT = Gait("Trot", (0.0, 0.5, 0.5, 0.0))
PACE = Gait("Pace", (0.0, 0.5, 0.0, 0.5))
V2_START_STEP = 158_400
V3_START_STEP = 230_400


def _configure_locomotion_task(
    cfg,
    gait: Gait,
    *,
    command_ranges: VelocityPostureCommandCfg.Ranges,
    rel_standing_envs: float = 0.2,
    smoothness_scale: float = 1.0,
    track_posture_weight: float = 1.5,
    pitch_scale: float = 4.0,
    roll_scale: float = 4.0,
    height_scale: float = 25.0,
    body_orientation_weight: float = -0.2,
):
    cfg.rewards["foot_gait"].params["offset"] = list(gait.offsets)
    cfg.scene.num_envs = 1024
    cfg.commands["twist"] = VelocityPostureCommandCfg(
        entity_name="robot",
        resampling_time_range=(3.0, 7.0),
        rel_standing_envs=rel_standing_envs,
        debug_vis=False,
        ranges=command_ranges,
    )
    cfg.observations["actor"].terms["phase"].func = phase_from_velocity_command
    cfg.observations["critic"].terms["phase"].func = phase_from_velocity_command
    cfg.rewards["track_posture"] = RewardTermCfg(
        func=track_body_posture,
        weight=track_posture_weight,
        params={
            "command_name": "twist",
            "nominal_base_height": 0.32,
            "pitch_scale": pitch_scale,
            "roll_scale": roll_scale,
            "height_scale": height_scale,
        },
    )
    cfg.rewards["body_orientation_l2"].weight = body_orientation_weight
    cfg.rewards["action_rate_l2"].weight = -0.05 * smoothness_scale
    cfg.rewards["foot_slip"].weight = -0.25 * smoothness_scale
    return cfg


def locomotion_v1_env_cfg(gait: Gait):
    cfg = unitree_go2_flat_env_cfg()
    return _configure_locomotion_task(
        cfg,
        gait,
        command_ranges=VelocityPostureCommandCfg.Ranges(
            lin_vel_x=(-0.75, 1.25),
            lin_vel_y=(-0.4, 0.4),
            ang_vel_z=(-0.75, 0.75),
            body_pitch=(-0.30, 0.30),
            body_roll=(-0.20, 0.20),
            base_height_offset=(-0.06, 0.06),
        ),
    )


def locomotion_v2_env_cfg(gait: Gait):
    """Second locomotion stage: expand the speed envelope with a preserved counter offset."""
    cfg = unitree_go2_flat_env_cfg()
    _configure_locomotion_task(
        cfg,
        gait,
        command_ranges=VelocityPostureCommandCfg.Ranges(
            lin_vel_x=(-0.75, 1.0),
            lin_vel_y=(-0.4, 0.4),
            ang_vel_z=(-0.75, 0.75),
            body_pitch=(-0.30, 0.30),
            body_roll=(-0.20, 0.20),
            base_height_offset=(-0.06, 0.06),
        ),
        rel_standing_envs=0.1,
        smoothness_scale=0.8,
    )
    cfg.commands["twist"].resampling_time_range = (1.0, 3.0)
    # The base velocity curriculum uses absolute counters and would jump straight
    # to its late 2 m/s stage when restoring a checkpoint with a high counter.
    cfg.curriculum.pop("command_vel", None)
    # `track_posture` is the command-relative pitch/roll/height objective.
    # A level-only orientation penalty would oppose nonzero posture commands.
    cfg.rewards["body_orientation_l2"].weight = 0.0
    cfg.rewards["track_linear_velocity"].weight = 2.0
    cfg.curriculum["speed_envelope"] = CurriculumTermCfg(
        func=velocity_posture_commands,
        params={
            "command_name": "twist",
            "start_step": V2_START_STEP,
            "stages": [
                {
                    "step": 0,
                    "lin_vel_x": (-0.75, 1.0),
                    "body_pitch": (-0.10, 0.10),
                    "body_roll": (-0.08, 0.08),
                    "base_height_offset": (-0.02, 0.02),
                },
                {
                    "step": 14_400,
                    "lin_vel_x": (-0.75, 1.5),
                    "body_pitch": (-0.10, 0.10),
                    "body_roll": (-0.08, 0.08),
                    "base_height_offset": (-0.02, 0.02),
                },
                {
                    "step": 36_000,
                    "lin_vel_x": (-0.75, 2.0),
                    "body_pitch": (0.0, 0.0),
                    "body_roll": (0.0, 0.0),
                    "base_height_offset": (0.0, 0.0),
                },
            ],
        },
    )
    return cfg


def locomotion_v3_env_cfg(gait: Gait):
    """Third locomotion stage: retain posture authority while extending V2 to 2 m/s."""
    cfg = locomotion_v2_env_cfg(gait)
    cfg.commands["twist"].ranges = VelocityPostureCommandCfg.Ranges(
        lin_vel_x=(-0.75, 1.5),
        lin_vel_y=(-0.4, 0.4),
        ang_vel_z=(-0.75, 0.75),
        body_pitch=(-0.20, 0.20),
        body_roll=(-0.15, 0.15),
        base_height_offset=(-0.04, 0.04),
    )
    cfg.curriculum["speed_envelope"].params = {
        "command_name": "twist",
        "start_step": V3_START_STEP,
        "stages": [
            {
                "step": 0,
                "lin_vel_x": (-0.75, 1.5),
                "body_pitch": (-0.20, 0.20),
                "body_roll": (-0.15, 0.15),
                "base_height_offset": (-0.04, 0.04),
            },
            {
                "step": 24_000,
                "lin_vel_x": (-0.75, 2.0),
                "body_pitch": (-0.15, 0.15),
                "body_roll": (-0.10, 0.10),
                "base_height_offset": (-0.03, 0.03),
            },
        ],
    }
    return cfg


def locomotion_play_env_cfg(gait: Gait):
    cfg = locomotion_v1_env_cfg(gait)
    cfg.scene.num_envs = 1
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    return cfg


def locomotion_rl_cfg(gait: Gait):
    cfg = unitree_go2_ppo_runner_cfg()
    cfg.experiment_name = gait.experiment_name
    cfg.max_iterations = 3000
    cfg.save_interval = 100
    return cfg


def register_tasks() -> None:
    stages = (locomotion_v1_env_cfg, locomotion_v2_env_cfg, locomotion_v3_env_cfg)
    for gait in (TROT, PACE):
        for stage, env_factory in enumerate(stages, start=1):
            task_id = gait.task_id(stage)
            if task_id in list_tasks():
                continue
            register_mjlab_task(
                task_id=task_id,
                env_cfg=env_factory(gait),
                play_env_cfg=locomotion_play_env_cfg(gait),
                rl_cfg=locomotion_rl_cfg(gait),
                runner_cls=VelocityOnPolicyRunner,
            )
