"""Front-right tap reference tracking with the existing correction actor ABI."""

from pathlib import Path
import hashlib
import json
from dataclasses import replace

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from robot_types.reference_policy import validate_loop_reference
from go2_rl_skills_v1.task_families.locomotion import mdp

from go2_description import repository_root

from robot_types.reference import MotionReference
from robot_types.reference_policy import ReferencePlaybackCfg
from go2_rl_skills_v1.task_families.reference_tracking.action import reference_time_out
from go2_rl_skills_v1.task_families.reference_tracking.env import reference_env_cfg
from go2_rl_skills_v1.task_families.reference_tracking.rl import reference_rl_cfg
from go2_rl_skills_v1.task_families.reference_tracking import rewards, events
from . import tap_terms

GO2_TAP_TASK_ID = "Go2RLSkills-Go2-Tap-v1"
GO2_TAP_CYCLIC_TASK_ID = "Go2RLSkills-Go2-Tap-Cyclic-v1"
TAP_REFERENCE = repository_root() / "data/motions/go2/tap/tap.npz"


def go2_tap_env_cfg(play: bool = False, reference_path: str | Path | None = None):
    path = Path(reference_path) if reference_path is not None else TAP_REFERENCE
    duration = MotionReference.load(path).duration
    timing = ReferencePlaybackCfg(source_duration=duration, time_scale=1.0)
    return reference_env_cfg(
        reference_path=path, timing=timing, rewards=tap_rewards(), play=play
    )


def tap_rewards():
    return {
        "other_joint_tracking": RewardTermCfg(
            func=rewards.other_joint_tracking,
            weight=0.5,
            params={"joint_indices": (0, 1, 2, 6, 7, 8, 9, 10, 11)},
        ),
        "body_roll": RewardTermCfg(func=rewards.body_roll_tracking, weight=0.5),
        "body_quaternion": RewardTermCfg(
            func=rewards.body_quaternion_tracking, weight=0.25
        ),
        "clearance": RewardTermCfg(
            func=rewards.clearance_tracking,
            weight=4.0,
            params={"foot_index": 1, "std": 0.02},
        ),
        "support_contact": RewardTermCfg(
            func=rewards.support_contact_tracking,
            weight=0.5,
            params={"sensor_name": "feet"},
        ),
        "support_slip": RewardTermCfg(
            func=rewards.support_slip_cost, weight=-0.1, params={"sensor_name": "feet"}
        ),
        "xy_drift": RewardTermCfg(func=rewards.xy_drift_cost, weight=-0.5),
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
        "effort": RewardTermCfg(func=rewards.effort_cost, weight=-0.0005),
        "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-0.5),
        "fr_joint_tracking": RewardTermCfg(
            func=rewards.motion_joint_tracking,
            weight=3.0,
            params={"joint_indices": (3, 4, 5)},
        ),
        "tap_contact": RewardTermCfg(
            func=tap_terms.tap_contact_tracking,
            weight=2.0,
            params={"sensor_name": "feet"},
        ),
        "body_height": RewardTermCfg(
            func=tap_terms.tap_body_height_tracking, weight=1.0
        ),
        "stance_pose": RewardTermCfg(func=tap_terms.tap_stance_cost, weight=-1.0),
    }


def go2_tap_rl_cfg():
    cfg = reference_rl_cfg("go2_tap")
    cfg.max_iterations = 1500
    cfg.logger = "wandb"
    cfg.wandb_project = "go2-tap"
    cfg.actor.distribution_cfg["init_std"] = 0.3
    cfg.algorithm.entropy_coef = 0.003
    return cfg


def go2_tap_cyclic_env_cfg(
    play: bool = False, reference_path: str | Path | None = None
):
    cfg = go2_tap_env_cfg(play=play, reference_path=reference_path)
    action = cfg.actions["correction"]
    action.action_scale = 0.4
    path = Path(action.reference_path)
    manifest = json.loads(path.with_suffix(".playback.json").read_text())
    if manifest.get("source_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("tap playback manifest does not match the reference NPZ")
    action.timing = replace(
        action.timing,
        cycle_count=5 if play else 10,
        cycle_hold_s=0.0,
        loop_start_s=manifest["loop_start_s"],
        loop_end_s=manifest["loop_end_s"],
    )
    reference = MotionReference.load(path)
    validate_loop_reference(reference, action.timing)
    # Begin in contact, not 2.5 cm above the authored standing pose.
    cfg.scene.entities["robot"].init_state.pos = tuple(
        float(x) for x in reference.sample(0.0)["base_positions"]
    )
    action.cycle_count_range = None if play else (3, 10)
    if not play:
        cfg.events["tap_friction"] = EventTermCfg(
            func=events.randomize_contact_friction, mode="startup"
        )
        cfg.events["tap_gains"] = EventTermCfg(
            func=events.randomize_motor_gains, mode="startup"
        )
    # The base task shares its term mapping; copy before extending the critic only.
    cfg.observations["critic"].terms = {
        **cfg.observations["critic"].terms,
        "tap_state": ObservationTermCfg(func=tap_terms.tap_critic_state),
    }
    cfg.terminations["time_out"] = TerminationTermCfg(
        func=reference_time_out, time_out=True
    )
    cfg.episode_length_s = action.timing.episode_duration_s
    cfg.rewards["other_joint_tracking"] = RewardTermCfg(
        func=tap_terms.tap_support_joint_tracking, weight=2.0
    )
    cfg.rewards["body_stability"] = RewardTermCfg(
        func=tap_terms.tap_body_stability, weight=2.0
    )
    cfg.rewards["body_motion"] = RewardTermCfg(
        func=tap_terms.tap_body_motion_cost, weight=-0.5
    )
    cfg.rewards["motion_lift"] = RewardTermCfg(
        func=tap_terms.tap_motion_lift_progress, weight=8.0
    )
    # Accumulated displacement needs more weight than a slow slide incurs in velocity cost.
    cfg.rewards["stance_feet"] = RewardTermCfg(
        func=tap_terms.tap_stance_foot_drift_cost, weight=-4.5
    )
    cfg.rewards["body_height"].weight = 2.0
    cfg.rewards["support_contact"].weight = 1.0
    cfg.rewards["support_slip"] = RewardTermCfg(
        func=tap_terms.tap_support_slip_cost, weight=-1.0
    )
    cfg.rewards["action_rate"].weight = -0.025
    cfg.rewards["xy_drift"] = RewardTermCfg(
        func=tap_terms.tap_body_excursion_cost, weight=-1.0
    )
    cfg.rewards["clearance"].weight = 5.0
    cfg.rewards["clearance"].params["std"] = 0.01
    cfg.rewards["stance_pose"].weight = -1.5
    return cfg


def go2_tap_cyclic_rl_cfg():
    cfg = go2_tap_rl_cfg()
    cfg.experiment_name = "go2_tap_cyclic"
    cfg.max_iterations = 1000
    cfg.actor.distribution_cfg["init_std"] = 0.2
    cfg.algorithm.entropy_coef = 0.001
    return cfg
