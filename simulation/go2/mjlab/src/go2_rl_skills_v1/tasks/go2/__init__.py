"""Concrete Go2 task definitions."""

from .locomotion_trot import TROT_V1_TASK_ID, TROT_V2_TASK_ID, TROT_V3_TASK_ID
from .stand_from_scratch import GO2_STAND_TASK_ID
from .locomotion_trot_baseline import BASELINE_TASK_ID
from .marking import GO2_MARKING_TASK_ID

__all__ = [
    "BASELINE_TASK_ID",
    "TROT_V1_TASK_ID",
    "TROT_V2_TASK_ID",
    "TROT_V3_TASK_ID",
    "GO2_STAND_TASK_ID",
    "GO2_MARKING_TASK_ID",
]
