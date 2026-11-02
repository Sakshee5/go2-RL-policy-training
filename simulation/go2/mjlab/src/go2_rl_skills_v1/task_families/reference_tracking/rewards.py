"""Reusable reference tracking reward terms."""

import torch
from .observations import _reference_q
from go2_rl_skills_v1.task_families.locomotion import mdp


def motion_joint_tracking(env, joint_indices=(6, 7, 8)):
    """Track selected motion joints; marking defaults to the rear-left leg."""
    term = env.action_manager.get_term("correction")
    q = env.scene["robot"].data.joint_pos[:, term.joint_ids]
    return torch.exp(
        -((q[:, joint_indices] - _reference_q(env)[:, joint_indices]).square().mean(-1))
        / 0.04
    )


def other_joint_tracking(env, joint_indices=(0, 1, 2, 3, 4, 5, 9, 10, 11)):
    term = env.action_manager.get_term("correction")
    err = env.scene["robot"].data.joint_pos[:, term.joint_ids] - _reference_q(env)
    return torch.exp(-(err[:, joint_indices].square().mean(-1)) / 0.12)


def body_quaternion_tracking(env):
    term = env.action_manager.get_term("correction")
    actual = env.scene["robot"].data.root_link_quat_w
    target = term.reference_quat()
    # q and -q encode the same orientation.
    return torch.exp(
        -(1.0 - torch.abs(torch.sum(actual * target, dim=-1))).square() / 0.02
    )


def body_roll_tracking(env):
    term = env.action_manager.get_term("correction")
    actual = env.scene["robot"].data.projected_gravity_b
    q = term.reference_quat()
    w, x, y, z = q.unbind(-1)
    # inverse(q) * (0,0,-1), WXYZ body gravity target
    target = torch.stack(
        (2 * (w * y - x * z), -2 * (y * z + w * x), -1 + 2 * (x * x + y * y)), dim=-1
    )
    return torch.exp(-(actual[:, 1] - target[:, 1]).square() / 0.04)


def clearance_tracking(env, foot_index: int = 2, std: float = 0.1):
    term = env.action_manager.get_term("correction")
    actual = env.scene["robot"].data.site_pos_w[:, term.foot_site_ids, 2] - 0.022
    # Reference contains signed spherical-foot surface height above its plane.
    return torch.exp(
        -(actual[:, foot_index] - term.foot_heights()[:, foot_index]).square() / std**2
    )


def support_contact_tracking(env, sensor_name: str):
    term = env.action_manager.get_term("correction")
    found = mdp.foot_contact(env, sensor_name)
    mask = term.grounded().float()
    return torch.sum(found * mask, dim=-1) / torch.clamp(mask.sum(-1), min=1.0)


def support_slip_cost(env, sensor_name: str):
    term = env.action_manager.get_term("correction")
    velocity = env.scene["robot"].data.site_lin_vel_w[:, term.foot_site_ids, :2]
    return torch.sum(velocity.square().sum(-1) * term.grounded().float(), dim=-1)


def xy_drift_cost(env):
    term = env.action_manager.get_term("correction")
    return torch.sum(
        (env.scene["robot"].data.root_link_pos_w[:, :2] - term.anchor_xy).square(),
        dim=-1,
    )


def effort_cost(env):
    return torch.mean(env.scene["robot"].data.actuator_force.square(), dim=-1)
