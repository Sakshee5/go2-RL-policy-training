from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import torch

from go2_rl_skills_v1.tasks.go2.locomotion_terms import VelocityPostureCommand  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.utils.wrappers import VideoRecorder  # noqa: E402

def main() -> int:
    if len(sys.argv) != 11:
        print(
            "Usage: python evaluation/go2/render_locomotion_demo.py <task_id> <checkpoint_path> <video_path> <num_steps> <lin_x> <lin_y> <yaw> <pitch> <roll> <height_offset>",
            file=sys.stderr,
        )
        return 2

    task_id, checkpoint_path, video_path, num_steps_str, lin_x, lin_y, yaw, pitch, roll, height_offset = sys.argv[1:]
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    video_path = Path(video_path).expanduser().resolve()
    num_steps = int(num_steps_str)

    target_command = torch.tensor(
        [[float(lin_x), float(lin_y), float(yaw), float(pitch), float(roll), float(height_offset)]],
        dtype=torch.float32,
    )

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

    existing_files = {p.resolve() for p in video_dir.glob("*.mp4")}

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

    base_env = env.unwrapped
    command_term = base_env.command_manager.get_term("twist")
    if not isinstance(command_term, VelocityPostureCommand):
        raise TypeError(f"Expected VelocityPostureCommand, got {type(command_term)!r}")

    target_command = target_command.to(base_env.device)

    with torch.no_grad():
        for _ in range(num_steps):
            command_term.command_buffer[:, :] = target_command
            command_term.is_standing_env[:] = False
            obs = env.get_observations()
            actions = policy(obs)
            env.step(actions)

    env.close()

    generated = [p.resolve() for p in video_dir.glob("*.mp4")]
    new_files = [p for p in generated if p not in existing_files]
    if new_files:
        latest = max(new_files, key=lambda p: p.stat().st_mtime)
    elif generated:
        latest = max(generated, key=lambda p: p.stat().st_mtime)
    else:
        raise RuntimeError(f"No video produced under {video_dir}")
    if latest != video_path.resolve():
        latest.replace(video_path)

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
