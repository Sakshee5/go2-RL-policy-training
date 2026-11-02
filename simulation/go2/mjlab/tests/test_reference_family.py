"""Behavioral regression contract specified before extracting the task family."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
from go2_rl_skills_v1.tasks.go2 import marking, tap


def configuration_summary(cfg):
    action = cfg.actions["correction"]
    return {
        "episode_length_s": cfg.episode_length_s,
        "timing": vars(action.timing),
        "action_scale": action.action_scale,
        "cycle_count_range": action.cycle_count_range,
        "rewards": {name: {"weight": term.weight, "params": term.params}
                    for name, term in cfg.rewards.items()},
        "actor_terms": list(cfg.observations["actor"].terms),
        "critic_terms": list(cfg.observations["critic"].terms),
        "events": list(cfg.events),
        "num_envs": cfg.scene.num_envs,
        "initial_position": cfg.scene.entities["robot"].init_state.pos,
        "decimation": cfg.decimation,
        "physics_dt": cfg.sim.mujoco.timestep,
    }


@pytest.mark.parametrize("name", ["marking", "marking_robust", "tap", "tap_cyclic"])
@pytest.mark.parametrize("play", [False, True])
def test_training_configuration_preserved(name, play):
    factories = {
        "marking": marking.go2_marking_env_cfg,
        "marking_robust": lambda **kw: marking.go2_marking_env_cfg(robust=True, **kw),
        "tap": tap.go2_tap_env_cfg,
        "tap_cyclic": tap.go2_tap_cyclic_env_cfg,
    }
    actual = configuration_summary(factories[name](play=play))
    expected = json.loads(Path(__file__).with_name("reference_family_baseline.json").read_text())
    assert json.loads(json.dumps(actual)) == expected[f"{name}:{play}"]


def test_task_discovery_never_reads_local_outputs():
    program = """
from pathlib import Path
read_bytes, read_text, open_file = Path.read_bytes, Path.read_text, Path.open

def checked(original):
    def call(path, *args, **kwargs):
        if 'outputs' in path.parts:
            raise AssertionError(f'task discovery depends on local artifact: {path}')
        return original(path, *args, **kwargs)
    return call
Path.read_bytes = checked(read_bytes)
Path.read_text = checked(read_text)
Path.open = checked(open_file)
import go2_rl_skills_v1.tasks
from mjlab.tasks.registry import list_tasks
assert 'Go2RLSkills-Go2-Tap-v1' in list_tasks()
assert 'Go2RLSkills-Go2-Tap-Cyclic-v1' in list_tasks()
assert 'Go2RLSkills-Go2-Marking-v1' in list_tasks()
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
