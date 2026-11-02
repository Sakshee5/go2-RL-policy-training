#!/usr/bin/env python3
"""Export a marking-v1 bundle from the trained RSL-RL actor checkpoint."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from go2_description import marking_reference
from robot_types.reference_policy import ReferencePlaybackCfg
import torch
from go2_rl_skills_v1.task_families.reference_tracking.export import export_reference_policy, load_checkpoint_actor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="RSL-RL PPO .pt checkpoint")
    parser.add_argument("--agent-config", required=True, type=Path, help="saved params/agent.yaml")
    parser.add_argument("--reference", type=Path, default=marking_reference())
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    actor = load_checkpoint_actor(args.checkpoint, args.agent_config)
    output = export_reference_policy(actor, args.output_dir, args.reference, action_name="marking",
        timing=ReferencePlaybackCfg(source_duration=4.3, time_scale=1.5))
    provenance_path = output / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance.update({"checkpoint_name": args.checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "agent_config_sha256": hashlib.sha256(args.agent_config.read_bytes()).hexdigest(),
        "torch_version": torch.__version__})
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(f"Wrote marking policy bundle: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
