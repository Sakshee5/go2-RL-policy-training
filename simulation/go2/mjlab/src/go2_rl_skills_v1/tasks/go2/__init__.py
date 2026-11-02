"""Concrete Go2 task definitions."""

from .locomotion import PACE, PRONK, TROT
from .stand_from_scratch import GO2_STAND_TASK_ID
from .locomotion_trot_baseline import BASELINE_TASK_ID
from .marking import GO2_MARKING_TASK_ID

__all__ = [
    "BASELINE_TASK_ID",
    "PACE",
    "PRONK",
    "TROT",
    "GO2_STAND_TASK_ID",
    "GO2_MARKING_TASK_ID",
]
