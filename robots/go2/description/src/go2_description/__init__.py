"""Go2 identity and packaged raw model; simulator overlays belong to consumers."""
from pathlib import Path
import os

JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf"))
FOOT_NAMES = ("FL", "FR", "RL", "RR")
MOTOR_INDICES = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
GO2_XML = Path(__file__).parent / "assets" / "go2.xml"

def repository_root() -> Path:
    """Locate checkout-only examples/configuration independently of caller cwd."""
    override = os.environ.get("GO2_REPO_ROOT")
    starts = [Path(override)] if override else [Path(__file__).resolve().parent, Path.cwd()]
    for start in starts:
        for candidate in (start, *start.parents):
            if (candidate / ".go2-monorepo").is_file():
                return candidate
    raise FileNotFoundError("Go2 checkout data not found; set GO2_REPO_ROOT or pass explicit artifact paths")

def marking_reference() -> Path:
    return repository_root() / "data/motions/go2/marking/leg-lift-mark.npz"

# Canonical limits from the packaged XML; parity-tested against compiled model.
JOINT_LIMITS = ((-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776), (-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776), (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776), (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776))
