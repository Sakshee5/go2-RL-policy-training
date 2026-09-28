"""Central numerical defaults shared by editing and trajectory generation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Numerical settings in metres and radians.

    The weights multiply residuals before bounded least-squares optimization.
    They are deliberately explicit so pose editing and generation use the same
    units and priorities.
    """

    contact_tolerance_m: float = 0.001
    orientation_tolerance_rad: float = 0.017453292519943295  # one degree
    position_target_weight_per_m: float = 100.0
    orientation_target_weight_per_rad: float = 1.0
    base_position_posture_weight_per_m: float = 0.20
    base_orientation_posture_weight_per_rad: float = 0.10
    joint_posture_weight_per_rad: float = 0.10
    max_nfev: int = 80
