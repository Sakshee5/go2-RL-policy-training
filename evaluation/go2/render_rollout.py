from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.utils.wrappers import VideoRecorder  # noqa: E402

def main() -> int:
    if len(sys.argv) != 5:
        print(
            "Usage: python scripts/render_rollout.py <task_id> <checkpoint_path> <video_path> <num_steps>",
            file=sys.stderr,
        )
        return 2

    task_id, checkpoint_path, video_path, num_steps_str = sys.argv[1:]
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    video_path = Path(video_path).expanduser().resolve()
    num_steps = int(num_steps_str)

    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")

    configure_torch_backends()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.viewer.height = 720
    env_cfg.viewer.width = 1280

    agent_cfg = load_rl_cfg(task_id)
    render_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
    video_dir = video_path.parent
    video_dir.mkdir(parents=True, exist_ok=True)

    render_env = VideoRecorder(
        render_env,
        video_folder=video_dir,
        step_trigger=lambda step: step == 0,
        video_length=num_steps,
        disable_logger=False,
    )

    env = RslRlVecEnvWrapper(render_env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    with torch.no_grad():
        for _ in range(num_steps):
            obs = env.get_observations()
            actions = policy(obs)
            env.step(actions)

    env.close()

    generated = sorted(video_dir.glob("*.mp4"))
    if not generated:
        raise RuntimeError(f"No video produced under {video_dir}")
    latest = generated[-1]
    if latest != video_path:
        latest.replace(video_path)
    print(f"Rendered rollout to {video_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
