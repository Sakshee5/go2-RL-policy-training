"""Discrete teleop requests shared by keyboard and controller input sources."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CommandEvent:
    key: str
    timestamp_s: float
    epoch: int
