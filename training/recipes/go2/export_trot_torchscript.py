#!/usr/bin/env python3
"""One-shot export of the trot RSL-RL checkpoint to TorchScript.

Why TorchScript (not ONNX):
  This workspace's controller is Python + PyTorch. TorchScript loads with the
  torch we already install, needs no onnxruntime, and matches the current
  closed-loop path. Prefer ONNX later if we move to Unitree's C++ deploy
  stack / onnxruntime on hardware.

This script does NOT depend on go2-rl-skills-v1 or mjlab. It rebuilds the
known actor topology (50-D obs, ELU MLP 512-256-128, empirical normalizer)
from the training contract, loads actor_state_dict, and traces it.

Usage (from workspace root, with torch available):

  uv run --project robots/go2/runtime python training/recipes/go2/export_trot_torchscript.py \\
    --checkpoint policies/go2/trot/model_12596.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn


OBS_DIM = 50
ACTION_DIM = 12
HIDDEN_DIMS = (512, 256, 128)
# Matches go2-rl-skills / Unitree Go2 deploy defaults (policy joint order).
DEFAULT_JOINT_POS = (
    -0.1,
    0.9,
    -1.8,
    0.1,
    0.9,
    -1.8,
    -0.1,
    0.9,
    -1.8,
    0.1,
    0.9,
    -1.8,
)
ACTION_SCALE = 0.25
NORMALIZER_EPS = 1e-2
DEFAULT_POLICY_DIR = Path(__file__).resolve().parents[3] / "policies/go2/trot"


class EmpiricalNormalization(nn.Module):
    """Running-mean/std normalizer matching rsl_rl.modules.EmpiricalNormalization."""

    def __init__(self, shape: int, eps: float = NORMALIZER_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("_mean", torch.zeros(1, shape))
        self.register_buffer("_var", torch.ones(1, shape))
        self.register_buffer("_std", torch.ones(1, shape))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)


class TrotActor(nn.Module):
    """Deterministic trot actor: normalize -> MLP mean action."""

    def __init__(self) -> None:
        super().__init__()
        self.obs_normalizer = EmpiricalNormalization(OBS_DIM)
        layers: list[nn.Module] = []
        in_dim = OBS_DIM
        for hidden in HIDDEN_DIMS:
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.ELU())
            in_dim = hidden
        layers.append(nn.Linear(in_dim, ACTION_DIM))
        self.mlp = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs))


def _remap_state_dict(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map RSL-RL MLP module indices onto a plain Sequential."""
    # RSL-RL MLP: 0=Linear, 1=ELU, 2=Linear, 3=ELU, 4=Linear, 5=ELU, 6=Linear
    # Ours:       0=Linear, 1=ELU, 2=Linear, 3=ELU, 4=Linear, 5=ELU, 6=Linear
    out: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if key.startswith("distribution."):
            continue
        out[key] = value
    return out


def export(checkpoint: Path, output: Path, meta_output: Path) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "actor_state_dict" not in payload:
        raise KeyError(f"{checkpoint} has no actor_state_dict")

    actor = TrotActor()
    actor.load_state_dict(_remap_state_dict(payload["actor_state_dict"]), strict=True)
    actor.eval()

    example = torch.zeros(1, OBS_DIM)
    with torch.no_grad():
        traced = torch.jit.trace(actor, example)
        # Smoke the trace before saving.
        _ = traced(example)

    output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output))

    meta = {
        "format": "torchscript",
        "source_checkpoint": str(checkpoint),
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "hidden_dims": list(HIDDEN_DIMS),
        "activation": "elu",
        "obs_normalization": True,
        "normalizer_eps": NORMALIZER_EPS,
        "default_joint_pos": list(DEFAULT_JOINT_POS),
        "action_scale": ACTION_SCALE,
        "source_iter": payload.get("iter"),
        "rationale": (
            "TorchScript keeps deploy on the existing PyTorch stack with no "
            "onnxruntime dependency. Revisit ONNX for C++/Unitree hardware."
        ),
    }
    meta_output.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {output}")
    print(f"Wrote {meta_output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_POLICY_DIR / "model_12596.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_POLICY_DIR / "model_12596.ts",
    )
    parser.add_argument(
        "--meta-output",
        type=Path,
        help="Metadata path; defaults to OUTPUT.ts.meta.json beside the exported model.",
    )
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    meta_output = (args.meta_output.expanduser().resolve() if args.meta_output
                   else output.with_suffix(output.suffix + ".meta.json"))
    export(
        args.checkpoint.expanduser().resolve(),
        output,
        meta_output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
