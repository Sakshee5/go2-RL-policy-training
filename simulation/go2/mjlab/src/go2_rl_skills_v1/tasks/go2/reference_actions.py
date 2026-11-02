"""Go2 reference-action definitions used by training discovery and evaluation."""

from dataclasses import dataclass
from functools import partial
from collections.abc import Callable
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task, list_tasks
from .marking import go2_marking_env_cfg, go2_marking_rl_cfg, GO2_MARKING_TASK_ID
from .tap import (
    go2_tap_env_cfg,
    go2_tap_rl_cfg,
    go2_tap_cyclic_env_cfg,
    go2_tap_cyclic_rl_cfg,
    GO2_TAP_TASK_ID,
    GO2_TAP_CYCLIC_TASK_ID,
)


@dataclass(frozen=True)
class ReferenceAction:
    task_id: str
    env_factory: Callable
    rl_factory: Callable
    motion_foot: str
    cyclic: bool = False


REFERENCE_ACTIONS = {
    "marking": ReferenceAction(
        GO2_MARKING_TASK_ID, go2_marking_env_cfg, go2_marking_rl_cfg, "RL"
    ),
    "marking-robust": ReferenceAction(
        GO2_MARKING_TASK_ID + "-Robust",
        partial(go2_marking_env_cfg, robust=True),
        go2_marking_rl_cfg,
        "RL",
    ),
    "tap": ReferenceAction(GO2_TAP_TASK_ID, go2_tap_env_cfg, go2_tap_rl_cfg, "FR"),
    "tap-cyclic": ReferenceAction(
        GO2_TAP_CYCLIC_TASK_ID,
        go2_tap_cyclic_env_cfg,
        go2_tap_cyclic_rl_cfg,
        "FR",
        cyclic=True,
    ),
}


def register_tasks():
    for action in REFERENCE_ACTIONS.values():
        if action.task_id in list_tasks():
            continue
        register_mjlab_task(
            task_id=action.task_id,
            env_cfg=action.env_factory(),
            play_env_cfg=action.env_factory(play=True),
            rl_cfg=action.rl_factory(),
            runner_cls=MjlabOnPolicyRunner,
        )
