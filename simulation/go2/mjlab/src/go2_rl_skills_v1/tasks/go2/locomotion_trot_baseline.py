from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task

from go2_rl_skills_v1.task_families.locomotion.config.go2.env_cfgs import (
    unitree_go2_flat_env_cfg,
)
from go2_rl_skills_v1.task_families.locomotion.config.go2.rl_cfg import (
    unitree_go2_ppo_runner_cfg,
)
from go2_rl_skills_v1.task_families.locomotion.rl import VelocityOnPolicyRunner

BASELINE_TASK_ID = "Go2RLSkills-Go2-Locomotion-Trot-Baseline-v1"


def baseline_env_cfg():
    cfg = unitree_go2_flat_env_cfg()
    cfg.scene.num_envs = 1024
    return cfg


def baseline_play_env_cfg():
    cfg = unitree_go2_flat_env_cfg(play=True)
    cfg.scene.num_envs = 1
    return cfg


def baseline_rl_cfg():
    cfg = unitree_go2_ppo_runner_cfg()
    cfg.experiment_name = "go2_rl_skills_baseline"
    cfg.max_iterations = 2000
    cfg.save_interval = 100
    return cfg


def register_tasks() -> None:
    try:
        register_mjlab_task(
            task_id=BASELINE_TASK_ID,
            env_cfg=baseline_env_cfg(),
            play_env_cfg=baseline_play_env_cfg(),
            rl_cfg=baseline_rl_cfg(),
            runner_cls=VelocityOnPolicyRunner,
        )
    except ValueError:
        pass
