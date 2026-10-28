"""Independent reward recipes for locomotion gaits and training stages.

Defaults come from the Go2 environment configuration. Shared stage settings are
applied first, then each recipe overrides only its gait-specific objectives.
"""

from dataclasses import replace

from mjlab.managers.reward_manager import RewardTermCfg

from .locomotion_terms import track_body_posture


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
    """Apply the forward-bound objectives used by the exported seed-44 policy."""
    rewards = _stage_rewards(rewards, stage)
    rewards["foot_gait"].weight = 6.
    rewards["foot_gait"].params.update(threshold=.4, synchronization_weight=1.)
    linear = rewards["track_linear_velocity"]
    linear.weight = 3.
    rewards["track_planar_velocity"] = replace(
        linear, weight=2., params={**linear.params, "std": .3, "vertical_weight": 0.},
    )
    return rewards
