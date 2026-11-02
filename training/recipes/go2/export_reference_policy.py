#!/usr/bin/env python3
"""Export a named, validated reference-correction action bundle for runtime."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from go2_rl_skills_v1.task_families.reference_tracking.export import export_reference_policy, load_checkpoint_actor, load_reference_timing, load_reference_action_scale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--agent-config", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--action-name", required=True)
    parser.add_argument("--playback-mode", choices=("once", "cyclic"), required=True)
    parser.add_argument("--env-config", type=Path, help="saved params/env.yaml; defaults beside --agent-config")
    args = parser.parse_args()
    env_config = args.env_config or args.agent_config.with_name("env.yaml")
    timing = load_reference_timing(env_config)
    actor = load_checkpoint_actor(args.checkpoint,args.agent_config)
    provenance = {"checkpoint_name":args.checkpoint.name,
        "checkpoint_sha256":hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "agent_config_sha256":hashlib.sha256(args.agent_config.read_bytes()).hexdigest(),
        "env_config_sha256":hashlib.sha256(env_config.read_bytes()).hexdigest()}
    output = export_reference_policy(actor,args.output_dir,args.reference,action_name=args.action_name,
        timing=timing,playback_mode=args.playback_mode,provenance=provenance,
        action_scale=load_reference_action_scale(env_config))
    print(f"Exported action bundle: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
