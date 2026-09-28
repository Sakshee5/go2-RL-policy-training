#!/usr/bin/env python3
"""Evaluate full marking episodes in native MuJoCo; no optimizer or hardware."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from go2_description import marking_reference
import torch
from go2_rl_skills_v1.marking.evaluation import evaluate_episodes, run_native_evaluation
from go2_rl_skills_v1.marking.export import load_checkpoint_actor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--bundle", type=Path)
    source.add_argument("--episodes", type=Path, help="re-score previously measured episode rows")
    source.add_argument("--zero-correction", action="store_true", help="untrained PD feasibility probe only")
    parser.add_argument("--agent-config", type=Path)
    parser.add_argument("--reference", type=Path, default=marking_reference())
    parser.add_argument("--nominal-episodes", type=int, default=20)
    parser.add_argument("--nominal-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.nominal_episodes < 1:
        parser.error("nominal episodes must be positive")
    if args.episodes:
        rows = json.loads(args.episodes.read_text())
        if isinstance(rows, dict):
            rows = rows["episodes"]
        result = {"episodes": rows, "report": evaluate_episodes(rows)}
    else:
        if args.checkpoint:
            if args.agent_config is None:
                parser.error("--checkpoint requires --agent-config params/agent.yaml")
            actor = load_checkpoint_actor(args.checkpoint, args.agent_config)
        elif args.bundle:
            actor = torch.jit.load(str(args.bundle / "model.ts"), map_location="cpu").eval()
            args.reference = args.bundle / "reference.npz"
        else:
            class ZeroCorrection(torch.nn.Module):
                def forward(self, observation):
                    return torch.zeros_like(observation[:, :12])
            actor = ZeroCorrection()
        result = run_native_evaluation(actor, args.reference, nominal_episodes=args.nominal_episodes,
            include_disturbances=not args.nominal_only, seed=args.seed, video_path=args.video)
        result["untrained_probe"] = args.zero_correction
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["report"], indent=2, allow_nan=False))
    return 0 if result["report"]["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
