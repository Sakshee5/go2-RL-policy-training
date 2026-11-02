"""Independent reward recipes for locomotion gaits and training stages.

Defaults come from the Go2 environment configuration. Each function only adds
terms or overrides settings that differ for that gait and stage.
"""

from mjlab.managers.reward_manager import RewardTermCfg

from .locomotion_terms import track_body_posture


def _locomotion_rewards(rewards, stage):
    """Shared posture tracking and stage weights; each gait adds its overrides."""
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
    if stage >= 2:
        rewards["action_rate_l2"].weight = -0.04
        rewards["foot_slip"].weight = -0.2
        rewards["track_linear_velocity"].weight = 2.0
    return rewards


def trot_rewards(rewards, stage):
    """Apply trot-specific reward settings for the requested stage."""
    rewards = _locomotion_rewards(rewards, stage)
    rewards["body_orientation_l2"].weight = -0.2 if stage == 1 else 0.0
    return rewards


def pace_rewards(rewards, stage):
    """Apply pace-specific reward settings for the requested stage."""
    rewards = _locomotion_rewards(rewards, stage)
    rewards["body_orientation_l2"].weight = 0.0
    rewards["foot_gait"].weight = 1.5
    rewards["foot_gait"].params["threshold"] = 0.5
    return rewards


def pronk_rewards(rewards, stage):
    """Initial synchronized-hop recipe; weights require rollout validation."""
    rewards = _locomotion_rewards(rewards, stage)
    rewards["body_orientation_l2"].weight = -0.2 if stage == 1 else 0.0
    rewards["foot_gait"].weight = 2.0
    rewards["foot_gait"].params.update(threshold=0.65, require_all_feet=True)
    # Whole-body flight necessarily has vertical speed and changing base height.
    rewards["track_linear_velocity"].params["vertical_weight"] = 0.0
    rewards["track_posture"].params["height_scale"] = 15.0
    rewards["soft_landing"].weight = -0.0025
    rewards["soft_landing"].params["force_threshold"] = 150.0
    rewards["action_rate_l2"].weight = -0.025
    rewards["foot_slip"].weight = -0.2
    if stage >= 3:
        # V2 gains speed at the expense of synchronization and landing forces.
        rewards["track_linear_velocity"].weight = 3.0
        rewards["track_linear_velocity"].params["std"] = 0.35
        rewards["foot_gait"].weight = 4.0
        rewards["soft_landing"].weight = -0.004
    # Retain attitude control and joint-limit penalties.
    return rewards
