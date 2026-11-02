"""Reference-policy domain randomization."""

import torch
from mjlab.managers.event_manager import requires_model_fields


@requires_model_fields("geom_friction")
def randomize_contact_friction(env, env_ids, friction_range=(0.3, 0.8)):
    """Use one surface coefficient per world on both participants in contacts."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    values = torch.empty(len(env_ids), device=env.device).uniform_(*friction_range)
    # Cover both sides consistently, including scenes with equal contact priority.
    env.sim.model.geom_friction[env_ids, :, 0] = values[:, None]


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def randomize_motor_gains(env, env_ids, scale_range=(0.8, 1.2)):
    """Cover globally weaker/stronger Go2 position motors in each world."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    scale = torch.empty(len(env_ids), device=env.device).uniform_(*scale_range)
    gain = env.sim.get_default_field("actuator_gainprm")
    bias = env.sim.get_default_field("actuator_biasprm")
    env.sim.model.actuator_gainprm[env_ids, :, 0] = scale[:, None] * gain[:, 0]
    env.sim.model.actuator_biasprm[env_ids, :, 1:3] = (
        scale[:, None, None] * bias[:, 1:3]
    )
