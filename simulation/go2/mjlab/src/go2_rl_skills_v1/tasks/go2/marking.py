"""Marking motion, reward profile and robustness settings."""

from go2_description import marking_reference
from pathlib import Path
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from go2_rl_skills_v1.task_families.locomotion import mdp
from go2_rl_skills_v1.task_families.reference_tracking import rewards
from go2_rl_skills_v1.task_families.reference_tracking.env import reference_env_cfg
from go2_rl_skills_v1.task_families.reference_tracking.rl import reference_rl_cfg
from robot_types.reference_policy import ReferencePlaybackCfg

GO2_MARKING_TASK_ID = "Go2RLSkills-Go2-Marking-v1"


def go2_marking_env_cfg(
    play: bool = False, robust: bool = False, reference_path: str | Path | None = None
):
    cfg = reference_env_cfg(
        reference_path=Path(reference_path)
        if reference_path is not None
        else marking_reference(),
        timing=ReferencePlaybackCfg(source_duration=4.3, time_scale=1.5),
        rewards=marking_rewards(),
        play=play,
    )
    if robust:
        cfg.events["robust_foot_friction"] = EventTermCfg(
            mode="startup",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(".*_foot_collision",)),
                "ranges": (0.35, 0.55),
                "operation": "abs",
                "axes": [0],
            },
        )
        cfg.events["robust_encoder_bias"] = EventTermCfg(
            mode="startup",
            func=dr.encoder_bias,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "bias_range": (-0.005, 0.005),
            },
        )
        cfg.events["robust_base_com"] = EventTermCfg(
            mode="startup",
            func=dr.body_com_offset,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
                "operation": "add",
                "ranges": {0: (-0.005, 0.005), 1: (-0.005, 0.005), 2: (-0.003, 0.003)},
            },
        )
        cfg.events["robust_velocity_kick"] = EventTermCfg(
            mode="interval",
            interval_range_s=(2.0, 4.0),
            func=mdp.push_by_setting_velocity,
            params={
                "velocity_range": {
                    "x": (-0.10, 0.10),
                    "y": (-0.10, 0.10),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (0.0, 0.0),
                }
            },
        )
        cfg.observations["actor"].enable_corruption = True
        cfg.observations["actor"].terms["gyro"].noise = Unoise(n_min=-0.05, n_max=0.05)
        cfg.observations["actor"].terms["gravity"].noise = Unoise(
            n_min=-0.01, n_max=0.01
        )
        cfg.observations["actor"].terms["q_error"].noise = Unoise(
            n_min=-0.003, n_max=0.003
        )
        cfg.observations["actor"].terms["dq"].noise = Unoise(n_min=-0.005, n_max=0.005)
    return cfg


def marking_rewards():
    return {
        "rl_joint_tracking": RewardTermCfg(
            func=rewards.motion_joint_tracking, weight=2.0
        ),
        "other_joint_tracking": RewardTermCfg(
            func=rewards.other_joint_tracking, weight=0.5
        ),
        "body_roll": RewardTermCfg(func=rewards.body_roll_tracking, weight=0.5),
        "body_quaternion": RewardTermCfg(
            func=rewards.body_quaternion_tracking, weight=0.25
        ),
        "clearance": RewardTermCfg(func=rewards.clearance_tracking, weight=0.5),
        "support_contact": RewardTermCfg(
            func=rewards.support_contact_tracking,
            weight=0.2,
            params={"sensor_name": "feet"},
        ),
        "support_slip": RewardTermCfg(
            func=rewards.support_slip_cost, weight=-0.05, params={"sensor_name": "feet"}
        ),
        "xy_drift": RewardTermCfg(func=rewards.xy_drift_cost, weight=-0.1),
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.03),
        "effort": RewardTermCfg(func=rewards.effort_cost, weight=-0.0005),
        "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-0.5),
    }


def go2_marking_rl_cfg():
    return reference_rl_cfg("go2_marking_reference_correction")
