#!/usr/bin/env python3
"""Check marking contracts and physics without PPO, training, W&B, or hardware."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from go2_description import marking_reference
import torch
from mjlab.envs import ManagerBasedRlEnv
from go2_rl_skills_v1.assets.robots import get_go2_robot_cfg
from go2_rl_skills_v1.tasks.go2.marking import go2_marking_env_cfg, go2_marking_rl_cfg
from go2_rl_skills_v1.task_families.locomotion.config.go2.env_cfgs import unitree_go2_flat_env_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.num_envs < 1:
        parser.error("positive steps and num-envs required")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA inaccessible to this process; check host/sandbox device access")
    baseline = unitree_go2_flat_env_cfg()
    rows = []
    for robust in (False, True):
        cfg = go2_marking_env_cfg(robust=robust)
        cfg.scene.num_envs = args.num_envs
        cfg.seed = 20260911
        robot, original = cfg.scene.entities["robot"], get_go2_robot_cfg()
        assert robot.collisions == original.collisions, "nominal contact altered"
        assert robot.articulation == original.articulation, "robot actuator configuration altered"
        assert asdict(cfg.sim) == asdict(baseline.sim), "walking simulation settings altered"
        runner = go2_marking_rl_cfg()
        assert not runner.actor.obs_normalization
        env = ManagerBasedRlEnv(cfg, device=args.device)
        try:
            observation, _ = env.reset()
            assert observation["actor"].shape == (args.num_envs, 56)
            # This deterministic linear actor has no optimizer or training state.
            actor = torch.nn.Linear(56, 12, device=args.device).eval()
            torch.nn.init.zeros_(actor.weight)
            torch.nn.init.zeros_(actor.bias)
            for _ in range(args.steps):
                with torch.inference_mode():
                    action = actor(observation["actor"])
                    observation, reward, terminated, truncated, _ = env.step(action)
                assert torch.isfinite(observation["actor"]).all()
                assert torch.isfinite(reward).all()
            rows.append({"robust": robust, "steps": args.steps,
                         "actor_shape": list(observation["actor"].shape),
                         "physics_matches_walking": True, "finite": True})
        finally:
            env.close()
    reference = marking_reference()
    report = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
              "device": args.device, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
              "checks": rows, "training_started": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
