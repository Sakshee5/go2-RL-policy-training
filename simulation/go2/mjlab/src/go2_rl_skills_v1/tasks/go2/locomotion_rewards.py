"""Independent reward recipes for locomotion gaits and training stages.

Defaults come from the Go2 environment configuration. Each function only adds
terms or overrides settings that differ for that gait and stage.
"""

from mjlab.managers.reward_manager import RewardTermCfg

from .locomotion_terms import track_body_posture


def trot_rewards(rewards, stage):
    """Apply trot-specific reward settings for the requested stage."""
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


def pace_rewards(rewards, stage):
    """Apply pace-specific reward settings for the requested stage."""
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
    rewards["body_orientation_l2"].weight = 0.0
    if stage >= 2:
        rewards["action_rate_l2"].weight = -0.04
        rewards["foot_slip"].weight = -0.2
        rewards["track_linear_velocity"].weight = 2.0
    rewards["foot_gait"].weight = 1.5
    rewards["foot_gait"].params["threshold"] = 0.5
    return rewards
