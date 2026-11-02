"""Fixed actor observation order for reference-correction policies."""

import math
import torch
from .abi import STANDING_Q


def _reference_q(env) -> torch.Tensor:
    return env.action_manager.get_term("correction").reference_q()


def reference_observation(env, component: str) -> torch.Tensor:
    robot = env.scene["robot"].data
    ref = _reference_q(env)
    action = env.action_manager.get_term("correction")
    phase = action.phase()
    values = {
        "gyro": robot.root_link_ang_vel_b,
        "gravity": robot.projected_gravity_b,
        "q_error": robot.joint_pos_biased[:, action.joint_ids] - ref,
        "dq": robot.joint_vel[:, action.joint_ids] * 0.05,
        "previous_action": action.previous_action,
        "sin_phase": torch.sin(2 * math.pi * phase)[:, None],
        "cos_phase": torch.cos(2 * math.pi * phase)[:, None],
        "reference_delta": ref - torch.as_tensor(STANDING_Q, device=env.device),
    }
    return values[component]
