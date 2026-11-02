"""Explicit task registration entrypoint."""

from go2_rl_skills_v1.tasks.go2.locomotion import register_tasks as register_go2_locomotion_tasks
from go2_rl_skills_v1.tasks.go2.stand_from_scratch import register_tasks as register_go2_stand_tasks
from go2_rl_skills_v1.tasks.go2.locomotion_trot_baseline import register_tasks as register_go2_trot_baseline_tasks

from go2_rl_skills_v1.tasks.go2.reference_actions import register_tasks as register_reference_actions


def register_all_tasks() -> None:
    register_go2_trot_baseline_tasks()
    register_go2_locomotion_tasks()
    register_go2_stand_tasks()
    register_reference_actions()
