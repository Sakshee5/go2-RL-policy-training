"""Explicit task registration entrypoint."""

from go2_rl_skills_v1.tasks.go2.posture_flat import register_tasks as register_go2_posture_tasks
from go2_rl_skills_v1.tasks.go2.stand_from_scratch import register_tasks as register_go2_stand_tasks
from go2_rl_skills_v1.tasks.go2.velocity_flat import register_tasks as register_go2_velocity_tasks
from go2_rl_skills_v1.tasks.go2.marking import register_tasks as register_go2_marking_tasks


def register_all_tasks() -> None:
    register_go2_velocity_tasks()
    register_go2_posture_tasks()
    register_go2_stand_tasks()
    register_go2_marking_tasks()
