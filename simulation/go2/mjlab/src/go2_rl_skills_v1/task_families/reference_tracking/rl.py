"""Shared actor/critic network and PPO defaults."""

from go2_rl_skills_v1.task_families.locomotion.config.go2.rl_cfg import (
    unitree_go2_ppo_runner_cfg,
)


def reference_rl_cfg(experiment_name: str):
    cfg = unitree_go2_ppo_runner_cfg()
    cfg.experiment_name = experiment_name
    cfg.max_iterations = 1500
    cfg.save_interval = 100
    cfg.clip_actions = 1.0
    cfg.actor.hidden_dims = (256, 128, 128)
    cfg.actor.activation = "elu"
    cfg.actor.obs_normalization = False
    cfg.critic.hidden_dims = (256, 128, 128)
    cfg.critic.activation = "elu"
    cfg.critic.obs_normalization = False
    return cfg
