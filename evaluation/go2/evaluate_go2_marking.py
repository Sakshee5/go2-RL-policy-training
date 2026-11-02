#!/usr/bin/env python3
"""Evaluate reference-action episodes in native MuJoCo; no optimizer or hardware."""

from __future__ import annotations
import argparse
from dataclasses import replace
import json
import hashlib
import yaml
from robot_types.reference_policy import validate_reference_policy_metadata
from pathlib import Path
from go2_rl_skills_v1.tasks.go2.reference_actions import REFERENCE_ACTIONS
import torch
from go2_rl_skills_v1.task_families.reference_tracking.evaluation import (
    evaluate_episodes,
    run_native_evaluation,
)
from go2_rl_skills_v1.task_families.reference_tracking.export import (
    load_checkpoint_actor,
    load_reference_action_scale,
    load_reference_timing,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--bundle", type=Path)
    source.add_argument(
        "--episodes", type=Path, help="re-score previously measured episode rows"
    )
    source.add_argument(
        "--zero-correction",
        action="store_true",
        help="untrained PD feasibility probe only",
    )
    parser.add_argument("--agent-config", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--task", choices=tuple(REFERENCE_ACTIONS), default="marking")
    parser.add_argument(
        "--cycles",
        type=int,
        help="Number of loops for a cyclic action (default: the action play configuration).",
    )
    parser.add_argument("--nominal-episodes", type=int, default=20)
    parser.add_argument("--nominal-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    definition = REFERENCE_ACTIONS[args.task]
    if args.cycles is not None and (not definition.cyclic or args.cycles < 1):
        parser.error("--cycles requires a cyclic action and a positive count")
    env_cfg = definition.env_factory(play=True, reference_path=args.reference)
    timing = env_cfg.actions["correction"].timing
    motion_foot = definition.motion_foot
    args.reference = Path(env_cfg.actions["correction"].reference_path)
    if args.nominal_episodes < 1:
        parser.error("nominal episodes must be positive")
    if args.episodes:
        rows = json.loads(args.episodes.read_text())
        if isinstance(rows, dict):
            rows = rows["episodes"]
        result = {
            "episodes": rows,
            "report": evaluate_episodes(rows, motion_foot=motion_foot),
        }
    else:
        if args.checkpoint:
            if args.agent_config is None:
                parser.error("--checkpoint requires --agent-config params/agent.yaml")
            actor = load_checkpoint_actor(args.checkpoint, args.agent_config)
            saved_env = args.agent_config.with_name("env.yaml")
            env_cfg.actions["correction"].action_scale = load_reference_action_scale(
                saved_env
            )
            timing = load_reference_timing(saved_env)
        elif args.bundle:
            actor = torch.jit.load(
                str(args.bundle / "model.ts"), map_location="cpu"
            ).eval()
            args.reference = args.bundle / "reference.npz"
            metadata = json.loads((args.bundle / "metadata.json").read_text())
            provenance = json.loads((args.bundle / "provenance.json").read_text())
            manifest = yaml.safe_load((args.bundle / "policy.yaml").read_text())
            if manifest["observation_adapter"] != "go2_reference_v1":
                parser.error("unsupported bundle observation adapter")
            validated = validate_reference_policy_metadata(
                metadata,
                args.reference,
                provenance,
                action_adapter=manifest["action_adapter"],
            )
            if hashlib.sha256(
                (args.bundle / "model.ts").read_bytes()
            ).hexdigest() != provenance.get("model_sha256"):
                parser.error("bundle model does not match provenance")
            if args.cycles is not None and validated.playback_mode != "cyclic":
                parser.error("--cycles requires a cyclic bundle")
            timing = validated.timing
            env_cfg.actions["correction"].action_scale = validated.action_scale
        else:

            class ZeroCorrection(torch.nn.Module):
                def forward(self, observation):
                    return torch.zeros_like(observation[:, :12])

            actor = ZeroCorrection()
        # The trained/exported clock is authoritative; explicit count overrides
        # change only repetition, preserving the trained loop, speed and holds.
        if args.cycles is not None:
            timing = replace(timing, cycle_count=args.cycles)
        env_cfg.actions["correction"].timing = timing
        env_cfg.actions["correction"].reference_path = str(args.reference)
        env_cfg.episode_length_s = timing.episode_duration_s
        result = run_native_evaluation(
            actor,
            args.reference,
            nominal_episodes=args.nominal_episodes,
            include_disturbances=not args.nominal_only,
            seed=args.seed,
            video_path=args.video,
            env_cfg=env_cfg,
            timing=timing,
            motion_foot=motion_foot,
        )
        result["untrained_probe"] = args.zero_correction
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["report"], indent=2, allow_nan=False))
    return 0 if result["report"]["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
