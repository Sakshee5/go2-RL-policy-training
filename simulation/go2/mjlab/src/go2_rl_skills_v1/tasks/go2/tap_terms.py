"""Front-right tapping objectives and privileged critic state."""

import torch
from go2_rl_skills_v1.task_families.locomotion import mdp


def tap_contact_tracking(env, sensor_name: str):
    term = env.action_manager.get_term("correction")
    expected = term.grounded().clone()
    # Permit touchdown near the plane despite the source's broad swing flag.
    expected[:, 1] = term.foot_heights()[:, 1] < 0.008
    found = mdp.foot_contact(env, sensor_name) > 0
    return (found == expected).float().mean(-1)


def tap_body_height_tracking(env, target_height: float = 0.295, std: float = 0.03):
    height = env.scene["robot"].data.root_link_pos_w[:, 2]
    return torch.exp(-(height - target_height).square() / std**2)


def tap_stance_cost(env):
    term = env.action_manager.get_term("correction")
    q = env.scene["robot"].data.joint_pos[:, term.joint_ids]
    standing = term.foot_heights()[:, 1] < 0.003
    return (q - term.reference_q()).square().mean(-1) * standing / 0.01


def tap_support_joint_tracking(env, std: float = 0.12):
    term = env.action_manager.get_term("correction")
    indices = (0, 1, 2, 6, 7, 8, 9, 10, 11)
    error = env.scene["robot"].data.joint_pos[:, term.joint_ids] - term.reference_q()
    return torch.exp(-error[:, indices].square().mean(-1) / std**2)


def tap_stance_foot_drift_cost(env, position_scale: float = 0.02):
    term = env.action_manager.get_term("correction")
    feet = env.scene["robot"].data.site_pos_w[:, term.foot_site_ids, :2]
    error = feet[:, (0, 2, 3)] - term.stance_foot_anchor_xy()[:, (0, 2, 3)]
    # A stationary pair must not dilute the cost of the third support sliding.
    return error.square().sum(-1).amax(-1) / position_scale**2


def tap_critic_state(env):
    """Privileged training state; the deployed actor still receives 56 values."""
    term = env.action_manager.get_term("correction")
    data = env.scene["robot"].data
    feet = data.site_pos_w[:, term.foot_site_ids, :2]
    error = feet[:, (0, 2, 3)] - term.stance_feet_xy[:, (0, 2, 3)]
    drift = torch.linalg.vector_norm(error, dim=-1) / 0.02
    # Observation reads must not capture stale reset kinematics as foot anchors.
    drift = torch.where(term.foot_anchor_pending[:, None], 0.0, drift)
    body_error = torch.linalg.vector_norm(
        data.root_link_pos_w[:, :2] - term.reference_xy(), dim=-1
    )
    return torch.cat(
        (drift, data.root_link_lin_vel_b / 0.12, body_error[:, None] / 0.03), dim=-1
    )


def tap_support_slip_cost(env, velocity_scale: float = 0.05):
    term = env.action_manager.get_term("correction")
    velocity = env.scene["robot"].data.site_lin_vel_w[:, term.foot_site_ids, :2]
    intended = term.grounded().clone()
    # Intended stance feet remain penalized even if an actor lifts them, so
    # losing contact cannot become a way to evade the anti-slip objective.
    intended[:, (0, 2, 3)] = True
    mask = intended.float()
    return (velocity.square().sum(-1) * mask).sum(-1) / (
        mask.sum(-1).clamp(min=1.0) * velocity_scale**2
    )


def tap_motion_lift_progress(env):
    term = env.action_manager.get_term("correction")
    desired = term.foot_heights()[:, 1]
    actual = env.scene["robot"].data.site_pos_w[:, term.foot_site_ids[1], 2] - 0.022
    # Only reward achieved lift during the authored swing. Episode maxima can
    # otherwise mistake the initial standing drop for a successful tap.
    return torch.clamp(actual / torch.clamp(desired, min=0.015), 0.0, 1.0) * (
        desired >= 0.015
    )


def tap_body_stability(env):
    data = env.scene["robot"].data
    # A soft upright/velocity target permits the small balance shift required
    # by three-foot support while discouraging repeated torso pumping.
    tilt = data.projected_gravity_b[:, :2].square().sum(-1) / 0.12**2
    velocity = data.root_link_lin_vel_b[:, :2].square().sum(-1) / 0.12**2
    angular = data.root_link_ang_vel_b.square().sum(-1) / 0.4**2
    return torch.exp(-tilt - 0.25 * velocity - 0.1 * angular)


def tap_body_excursion_cost(env, allowance: float = 0.02, position_scale: float = 0.03):
    term = env.action_manager.get_term("correction")
    drift = env.scene["robot"].data.root_link_pos_w[:, :2] - term.reference_xy()
    # Track the authored weight shift rather than penalizing the planned
    # displacement away from the initial standing pose.
    excess = (torch.linalg.vector_norm(drift, dim=-1) - allowance).clamp(min=0.0)
    return (excess / position_scale).square()


def tap_body_motion_cost(env, vertical_scale: float = 0.10, angular_scale: float = 0.5):
    data = env.scene["robot"].data
    return (data.root_link_lin_vel_b[:, 2] / vertical_scale).square() + (
        data.root_link_ang_vel_b / angular_scale
    ).square().sum(-1)
