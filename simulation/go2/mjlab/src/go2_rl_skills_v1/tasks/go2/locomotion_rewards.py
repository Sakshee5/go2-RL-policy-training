"""Independent reward recipes for locomotion gaits and training stages.

Defaults come from the Go2 environment configuration. Shared stage settings are
applied first, then each recipe overrides only its gait-specific objectives.
"""

from dataclasses import replace

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .locomotion_terms import (
    body_roll_rate_l2, foot_shank_clearance_l2, front_rear_width_l2, hip_deviation_l2,
    self_contact_cost, track_body_posture,
)


def _stage_rewards(rewards, stage):
    """Apply the shared posture objective and stage-specific reward weights."""
    rewards["track_posture"] = RewardTermCfg(
        func=track_body_posture,
        weight=1.5,
        params={
            "command_name": "twist",
            "nominal_base_height": 0.32,
            "pitch_scale": 4.0,
            "roll_scale": 4.0,
            "height_scale": 25.0,
        },
    )
    rewards["body_orientation_l2"].weight = -0.2 if stage == 1 else 0.0
    if stage >= 2:
        rewards["action_rate_l2"].weight = -0.04
        rewards["foot_slip"].weight = -0.2
        rewards["track_linear_velocity"].weight = 2.0
    return rewards


def trot_rewards(rewards, stage):
    """Apply trot-specific reward settings for the requested stage."""
    return _stage_rewards(rewards, stage)


def pace_rewards(rewards, stage):
    """Apply pace-specific reward settings for the requested stage."""
    rewards = _stage_rewards(rewards, stage)
    rewards["body_orientation_l2"].weight = 0.0
    rewards["foot_gait"].weight = 1.5
    rewards["foot_gait"].params["threshold"] = 0.5
    return rewards


def bound_rewards(rewards, stage):
    """Apply forward-bound objectives with independent lateral hip regularization."""
    rewards = _stage_rewards(rewards, stage)
    rewards["foot_gait"].weight = 6.
    rewards["roll_rate"] = RewardTermCfg(func=body_roll_rate_l2, weight=-1.)
    rewards["foot_gait"].params.update(threshold=.4, synchronization_weight=1.)
    linear = rewards["track_linear_velocity"]
    linear.weight = 3.
    rewards["track_planar_velocity"] = replace(
        linear, weight=2., params={**linear.params, "std": .3, "vertical_weight": 0.},
    )
    # Keep a restoring cost even when large thigh/calf motion saturates pose reward.
    rewards["hip_deviation"] = RewardTermCfg(
        func=hip_deviation_l2, weight=-5.,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint",)),
            "tolerance": .1,
        },
    )
    legs = ("FR", "FL", "RR", "RL")
    rewards["front_rear_width"] = RewardTermCfg(
        func=front_rear_width_l2, weight=-2.,
        params={"asset_cfg": SceneEntityCfg("robot", site_names=legs, preserve_order=True)},
    )
    rewards["foot_shank_clearance"] = RewardTermCfg(
        func=foot_shank_clearance_l2, weight=-2.,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", site_names=legs,
                body_names=tuple(f"{leg}_calf" for leg in legs), preserve_order=True,
            ),
            "clearance": .04,
        },
    )
    rewards["self_contact"] = RewardTermCfg(
        func=self_contact_cost, weight=-2., params={"sensor_name": "self_contact"},
    )
    return rewards
