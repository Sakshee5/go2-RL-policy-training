"""Generate and export an editable clip without importing the viewer."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np

from .robot import load_go2
from .serialization import export_npz, load_clip
from .trajectory import generate_trajectory


def _arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a Go2 dense reference trajectory from source JSON.")
    parser.add_argument("input", type=Path, help="editable source JSON")
    parser.add_argument("output", type=Path, help="dense output NPZ")
    parser.add_argument("--sample-rate", type=float, metavar="HZ", help="override the source generation sample rate")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _arguments()
    arguments = parser.parse_args(argv)
    if arguments.sample_rate is not None and (not np.isfinite(arguments.sample_rate) or arguments.sample_rate <= 0):
        parser.error("--sample-rate must be a positive finite number")

    started = time.perf_counter()
    try:
        robot = load_go2()
        clip = load_clip(arguments.input, robot)
        if arguments.sample_rate is not None:
            clip = replace(clip, sample_rate_hz=float(arguments.sample_rate))
        trajectory = generate_trajectory(clip, robot)
        export_npz(trajectory, arguments.output)
    except (OSError, ValueError) as exc:
        print(f"generation failed: {exc}", file=sys.stderr)
        return 1

    contact_failures = int(np.count_nonzero(np.asarray(trajectory.grounded) & ~np.asarray(trajectory.contact_satisfied)))
    pinned = np.zeros_like(np.asarray(trajectory.grounded), dtype=bool) if trajectory.pinned is None else np.asarray(trajectory.pinned)
    pin_errors = np.zeros_like(np.asarray(trajectory.foot_height_errors), dtype=float) if trajectory.pin_position_errors is None else np.asarray(trajectory.pin_position_errors)
    pin_failures = int(np.count_nonzero(pinned & (pin_errors > 0.001)))
    elapsed = time.perf_counter() - started
    print(f"samples: {len(trajectory.timestamps)}")
    print(f"ground-contact flags: {contact_failures}")
    print(f"pin flags: {pin_failures}")
    print(f"constraint failures: {int(np.count_nonzero(~np.asarray(trajectory.solver_success, dtype=bool)))}")
    print(f"wall time: {elapsed:.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
