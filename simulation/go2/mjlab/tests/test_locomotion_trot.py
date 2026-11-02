"""Public trot stages and compatibility with the preserved training checkpoint."""

from dataclasses import asdict

import torch

from go2_description import repository_root
from go2_rl_skills_v1.tasks.registry import register_all_tasks
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls


STAGES = tuple(f'Go2RLSkills-Go2-Locomotion-Trot-v{i}' for i in (1, 2, 3))


def test_all_trot_stages_are_discoverable_without_old_task_aliases():
    register_all_tasks()
    tasks = set(list_tasks())
    assert set(STAGES) <= tasks
    assert 'Go2RLSkills-Go2-Locomotion-Trot-Baseline-v1' in tasks
    assert not tasks.intersection({
        'Go2RLSkills-Go2-Flat-v1', 'Go2RLSkills-Go2-Posture-Flat',
        'Go2RLSkills-Go2-Posture-Speed-v4', 'Go2RLSkills-Go2-Posture-Speed-v5',
    })
    for task in STAGES:
        cfg = load_rl_cfg(task)
        assert cfg.experiment_name == 'go2_locomotion_trot'
        assert cfg.save_interval == 100
        assert cfg.max_iterations == 3000
    for task, start in zip(STAGES[1:], (158400, 230400)):
        assert load_env_cfg(task).curriculum['speed_envelope'].params['start_step'] == start


def test_existing_checkpoint_loads_in_renamed_training_path():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    register_all_tasks()
    cfg = load_env_cfg(STAGES[-1])
    cfg.scene.num_envs = 1
    agent_cfg = load_rl_cfg(STAGES[-1])
    raw_env = ManagerBasedRlEnv(cfg=cfg, device='cpu')
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
    try:
        runner = load_runner_cls(STAGES[-1])(env, asdict(agent_cfg), device='cpu')
        runner.load(str(repository_root() / 'policies/go2/trot/model_12596.pt'), strict=True, map_location='cpu')
        observations = env.get_observations()
        assert observations['actor'].shape == (1, 50)
        with torch.inference_mode():
            action = runner.get_inference_policy(device='cpu')(observations)
        assert action.shape == (1, 12)
        assert torch.isfinite(action).all()
    finally:
        env.close()
