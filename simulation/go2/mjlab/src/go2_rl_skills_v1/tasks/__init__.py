"""Concrete trainable tasks and registration helpers."""

from .registry import register_all_tasks

register_all_tasks()

__all__ = ["register_all_tasks"]
