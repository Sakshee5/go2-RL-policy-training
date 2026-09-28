"""MJLab training entrypoint with CUDA preference and an unavailable-GPU fallback."""
from __future__ import annotations

import sys


def device_arguments(arguments: list[str], cuda_available: bool) -> list[str]:
    """Keep explicit GPU selection; avoid MJLab indexing an empty GPU list."""
    explicit = any(arg == "--gpu-ids" or arg.startswith("--gpu-ids=") for arg in arguments)
    if cuda_available or explicit or not arguments or arguments[0].startswith("-"):
        return list(arguments)
    return [*arguments, "--gpu-ids", "None"]


def main() -> None:
    import torch

    arguments = sys.argv[1:]
    selected = device_arguments(arguments, torch.cuda.is_available())
    if selected != arguments:
        print("[go2] CUDA unavailable; using CPU for training.", file=sys.stderr)
    sys.argv[1:] = selected
    from mjlab.scripts.train import main as train

    train()


if __name__ == "__main__":
    main()
