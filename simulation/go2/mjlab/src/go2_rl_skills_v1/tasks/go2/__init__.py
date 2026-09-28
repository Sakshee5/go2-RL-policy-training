"""Concrete Go2 task definitions."""

from .posture_flat import POSTURE_TASK_ID
from .stand_from_scratch import GO2_STAND_TASK_ID
from .velocity_flat import BASELINE_TASK_ID
from .marking import GO2_MARKING_TASK_ID

__all__ = [
    "BASELINE_TASK_ID",
    "POSTURE_TASK_ID",
    "GO2_STAND_TASK_ID",
    "GO2_MARKING_TASK_ID",
]
