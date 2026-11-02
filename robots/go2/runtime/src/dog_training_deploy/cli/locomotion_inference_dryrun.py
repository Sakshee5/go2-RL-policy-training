from __future__ import annotations

import argparse
import time
from pathlib import Path
from threading import Lock

import torch
from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

from dog_training_deploy.config import add_channel_arguments, channel_config_from_args
from dog_training_deploy.dds import initialize_unitree_dds
from dog_training_deploy.go2.policy_config import resolve_policy_config
from dog_training_deploy.go2.policy_registry import make_policy_adapters
from dog_training_deploy.go2.locomotion_runtime import clamp_command, load_locomotion_policy, resolve_device


class LatestLowState:
    def __init__(self) -> None:
        self._lock = Lock()
        self._msg: LowState_ | None = None
        self._updates = 0

    def handle(self, msg: LowState_) -> None:
        with self._lock:
            self._msg = msg
            self._updates += 1

    def snapshot(self) -> tuple[LowState_ | None, int]:
        with self._lock:
            return self._msg, self._updates


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--gait", type=Path, metavar="PATH", help="Path to a gait YAML with command limits and phase timing.")
    selection.add_argument("--checkpoint", type=Path, help="Direct compatible 50-input TorchScript path.")
    add_channel_arguments(parser)
    parser.add_argument("--device", default=resolve_device())
    parser.add_argument(
        "--command",
        type=float,
        nargs=6,
        default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        metavar=("VX", "VY", "YAW", "PITCH", "ROLL", "HEIGHT"),
        help="Fixed 6D velocity and posture command used for the dry-run observation contract.",
    )
    parser.add_argument(
        "--period",
        type=float,
        default=0.5,
        help="Seconds between inference summaries.",
    )
    return parser.parse_args(argv)


def main() -> int:
    """Run checkpoint inference from live Unitree low-state without publishing commands."""

    args = parse_args()
    if args.period <= 0:
        raise ValueError("--period must be positive")

    config = channel_config_from_args(args)
    policy_config = resolve_policy_config(gait=args.gait, checkpoint=args.checkpoint)
    bundle = load_locomotion_policy(policy_config.model.expanduser().resolve(), device=args.device)
    builder, _ = make_policy_adapters(
        policy_config,
        default_joint_pos=bundle.default_joint_pos,
        action_scale=bundle.action_scale,
        device=bundle.device,
    )
    latest = LatestLowState()
    command_limits = torch.tensor(policy_config.command_limits, dtype=torch.float32, device=bundle.device)
    command = clamp_command(
        torch.tensor(args.command, dtype=torch.float32, device=bundle.device),
        command_limits,
    )

    initialize_unitree_dds(config, hardware=args.hardware)
    subscriber = ChannelSubscriber(config.lowstate_topic, LowState_)
    subscriber.Init(latest.handle, 10)

    print(
        "Dry-run inference listening on "
        f"{config.lowstate_topic} (domain={config.domain_id}, interface={config.interface})"
    )
    print(f"Policy config: {policy_config.observation_adapter} / {policy_config.action_adapter}")
    print(f"Checkpoint: {bundle.checkpoint}")
    print(
        "Command: "
        + ", ".join(f"{value:+.2f}" for value in command.detach().cpu().tolist())
    )

    try:
        with torch.no_grad():
            while True:
                low_state, updates = latest.snapshot()
                if low_state is None:
                    print("[dryrun] waiting for first lowstate message...")
                    time.sleep(args.period)
                    continue

                obs = builder.build(low_state, command)
                action = bundle.policy(obs)
                builder.update_last_action(action["actions"] if isinstance(action, dict) else action)
                flat_action = builder.last_action.detach().cpu()
                print(
                    "[dryrun] updates={} action_norm={:.3f} first3=[{:+.3f}, {:+.3f}, {:+.3f}]".format(
                        updates,
                        float(torch.linalg.norm(flat_action)),
                        float(flat_action[0]),
                        float(flat_action[1]),
                        float(flat_action[2]),
                    )
                )
                time.sleep(args.period)
    except KeyboardInterrupt:
        print("\nStopping dry-run inference.")
    finally:
        bundle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
