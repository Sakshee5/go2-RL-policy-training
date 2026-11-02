from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from go2_description import repository_root
from threading import Lock

import torch
from unitree_sdk2py.core.channel import (
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

from dog_training_deploy.cli.keyboard_command import KeyboardCommandSource
from dog_training_deploy.cli.hold_keyboard_command import HoldKeyboardCommandSource
from dog_training_deploy.cli.joycon_command import JoyConCommandSource
from dog_training_deploy.go2.state_stream import StateStreamClock
from dog_training_deploy.go2.animation_runtime import AnimationBundle
from dog_training_deploy.go2.action_catalog import resolve_action_bundle
from dog_training_deploy.go2.animation_supervisor import AnimationState, AnimationSupervisor, StateHealth
from dog_training_deploy.config import add_channel_arguments, channel_config_from_args
from dog_training_deploy.dds import initialize_unitree_dds
from dog_training_deploy.go2.hardware import (
    HARDWARE_DAMP_KD,
    confirm_hardware_takeover,
    make_low_cmd,
    publish_damp,
    release_sport_mode,
)
from dog_training_deploy.go2.policy_config import resolve_policy_config
from dog_training_deploy.go2.policy_registry import make_policy_adapters
from dog_training_deploy.go2.locomotion_runtime import (
    GO2_DAMPING,
    GO2_JOINT_IDS_MAP,
    GO2_STIFFNESS,
    clamp_command,
    extract_action_tensor,
    load_locomotion_policy,
    resolve_device,
)

_POLICY_JOINT_NAMES = (
    "fl_hip", "fl_thigh", "fl_calf",
    "fr_hip", "fr_thigh", "fr_calf",
    "rl_hip", "rl_thigh", "rl_calf",
    "rr_hip", "rr_thigh", "rr_calf",
)


def _nonnegative_finite_gain(value: str) -> float:
    gain = float(value)
    if not math.isfinite(gain) or gain < 0:
        raise argparse.ArgumentTypeError("gain must be finite and >= 0")
    return gain


def _positive_cycles(value: str) -> int:
    cycles = int(value)
    if cycles < 1:
        raise argparse.ArgumentTypeError("cycles must be a positive integer")
    return cycles


def _positive_finite_speed(value: str) -> float:
    speed = float(value)
    if not math.isfinite(speed) or speed <= 0:
        raise argparse.ArgumentTypeError("speed must be finite and > 0")
    return speed


class LatestLowState:
    def __init__(self) -> None:
        self._lock = Lock()
        self._msg: LowState_ | None = None
        self._updates = 0
        self._received_at = 0.0

    def handle(self, msg: LowState_) -> None:
        with self._lock:
            self._msg = msg
            self._updates += 1
            self._received_at = time.perf_counter()

    def snapshot(self) -> tuple[LowState_ | None, int, float]:
        with self._lock:
            return self._msg, self._updates, self._received_at


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--gait", type=Path, metavar="PATH", help="Path to a three-field gait YAML (default: robots/go2/configs/trot-v3.yaml).")
    selection.add_argument("--checkpoint", type=Path, help="Direct compatible 50-input TorchScript path.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--animation-bundle", type=Path, help="Direct self-contained action bundle directory.")
    actions.add_argument("--action", help="Named action from --action-catalog, triggered by M or Joy-Con Y.")
    parser.add_argument("--action-catalog", type=Path, default=repository_root() / "robots/go2/configs/actions.yaml")
    parser.add_argument("--action-cycles", type=_positive_cycles, default=None,
                        help="Bounded repetitions for a bundle trained with cyclic playback (default: bundle count).")
    add_channel_arguments(parser)
    parser.add_argument("--device", default=resolve_device())
    parser.add_argument(
        "--command",
        type=float,
        nargs=6,
        default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        metavar=("VX", "VY", "YAW", "PITCH", "ROLL", "HEIGHT"),
        help="Fixed 6D velocity and posture command used for closed-loop control.",
    )
    parser.add_argument(
        "--control-dt",
        type=float,
        default=0.02,
        help="Controller period in seconds.",
    )
    parser.add_argument(
        "--log-period",
        type=float,
        default=0.5,
        help="Seconds between status summaries.",
    )
    parser.add_argument(
        "--teleop",
        nargs="?",
        const="keyboard",
        choices=("keyboard", "keyboard-hold", "joycon"),
        help="Input: incremental keyboard (default), forward-only keyboard-hold window, or right Joy-Con.",
    )
    parser.add_argument("--hold-speed", type=_positive_finite_speed, default=0.5,
                        help="Forward speed in m/s while holding Space in keyboard-hold mode (default: 0.5).")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the hardware takeover confirmation prompt.",
    )
    parser.add_argument(
        "--damp-kd",
        type=float,
        default=HARDWARE_DAMP_KD,
        help="Velocity damping gain applied to every actuator on hardware exit.",
    )
    for policy_joint_idx, joint_name in enumerate(_POLICY_JOINT_NAMES):
        for gain_name, defaults in (("kp", GO2_STIFFNESS), ("kd", GO2_DAMPING)):
            parser.add_argument(
                f"--{gain_name}-{joint_name.replace('_', '-')}",
                dest=f"{gain_name}_{joint_name}",
                type=_nonnegative_finite_gain,
                default=defaults[policy_joint_idx],
                metavar="GAIN",
                help=f"{gain_name} gain for the {joint_name.replace('_', ' ')} motor.",
            )
    return parser.parse_args(argv)


def main() -> int:
    """Run locomotion checkpoint inference and publish Unitree LowCmd targets."""

    args = parse_args()
    if args.control_dt <= 0:
        raise ValueError("--control-dt must be positive")
    if (args.animation_bundle is not None or args.action) and args.control_dt != 0.02:
        raise ValueError("action playback requires --control-dt 0.02")
    if args.action_cycles is not None and args.animation_bundle is None and not args.action:
        raise ValueError("--action-cycles requires --action or --animation-bundle")
    if args.log_period <= 0:
        raise ValueError("--log-period must be positive")
    if args.damp_kd < 0:
        raise ValueError("--damp-kd must be >= 0")

    config = channel_config_from_args(args)
    policy_config = resolve_policy_config(
        gait=args.gait if args.gait is not None else (None if args.checkpoint else repository_root() / "robots/go2/configs/trot-v3.yaml"),
        checkpoint=args.checkpoint,
    )
    bundle = load_locomotion_policy(policy_config.model.expanduser().resolve(), device=args.device)
    builder, action_adapter = make_policy_adapters(
        policy_config,
        default_joint_pos=bundle.default_joint_pos,
        action_scale=bundle.action_scale,
        device=bundle.device,
    )
    animation_path = resolve_action_bundle(args.action, args.action_catalog) if args.action else args.animation_bundle
    animation = AnimationBundle.load(animation_path, device=bundle.device) if animation_path else None
    supervisor_options = {}
    if animation is not None:
        if args.action_cycles is not None:
            animation.set_cycles(args.action_cycles)
        supervisor_options["animation_duration_s"] = animation.duration_s
        if animation.playback_mode == "cyclic":
            timing = animation.timing
            supervisor_options.update(animation_duration_s=timing.cycle_duration_s, cyclic=True,
                                      cycles=timing.cycle_count, entry_hold_s=timing.entry_hold_s + timing.intro_duration_s,
                                      exit_hold_s=timing.exit_hold_s + timing.outro_duration_s)
    supervisor = AnimationSupervisor(tuple(float(x) for x in bundle.default_joint_pos.detach().cpu()), **supervisor_options)
    latest = LatestLowState()
    command = clamp_command(
        torch.tensor(args.command, dtype=torch.float32, device=bundle.device),
        bundle.command_limits,
    )
    input_source = None
    if args.teleop == "keyboard":
        input_source = KeyboardCommandSource(command, bundle.command_limits)
    elif args.teleop == "keyboard-hold":
        if animation is not None:
            raise ValueError("keyboard-hold does not support animation playback")
        command.zero_()
        input_source = HoldKeyboardCommandSource(command, bundle.command_limits, speed=args.hold_speed)
    elif args.teleop == "joycon":
        input_source = JoyConCommandSource(command, bundle.command_limits)
    reported_state = AnimationState.WALK
    keyboard_epoch = 0
    walking_command = command.clone()
    walking_targets: torch.Tensor | None = None
    last_animation_targets: torch.Tensor | None = None
    stiffness = tuple(getattr(args, f"kp_{joint}") for joint in _POLICY_JOINT_NAMES)
    damping = tuple(getattr(args, f"kd_{joint}") for joint in _POLICY_JOINT_NAMES)
    stream = StateStreamClock(simulated=not args.hardware, period_s=args.control_dt)
    crc = CRC()
    low_cmd = make_low_cmd()
    took_over = False

    initialize_unitree_dds(config, hardware=args.hardware)
    subscriber = ChannelSubscriber(config.lowstate_topic, LowState_)
    subscriber.Init(latest.handle, 10)
    publisher = ChannelPublisher(config.lowcmd_topic, LowCmd_)
    publisher.Init()

    print(
        "Closed-loop controller listening on "
        f"{config.lowstate_topic} (domain={config.domain_id}, interface={config.interface})"
    )
    print(f"Policy config: {policy_config.observation_adapter} / {policy_config.action_adapter}")
    print(f"Checkpoint: {bundle.checkpoint}")
    if animation is not None:
        print(f"Action: {animation.action_name} ({animation.playback_mode}, {animation.duration_s:.2f}s) from {animation.root}")
    print(
        "Command: "
        + ", ".join(f"{value:+.2f}" for value in command.detach().cpu().tolist())
    )

    next_log_at = time.perf_counter()
    try:
        if isinstance(input_source, (JoyConCommandSource, HoldKeyboardCommandSource)):
            input_source.start()
        if args.hardware:
            print("[hardware] waiting for first lowstate before taking over...")
            while latest.snapshot()[0] is None:
                now = time.perf_counter()
                if now >= next_log_at:
                    print("[controller] waiting for first lowstate message...")
                    next_log_at = now + args.log_period
                time.sleep(min(args.control_dt, 0.01))
            _, updates, _ = latest.snapshot()
            print(f"[hardware] received lowstate (updates={updates}).")
            if not args.yes:
                confirm_hardware_takeover()
            took_over = True
            release_sport_mode()

        if isinstance(input_source, HoldKeyboardCommandSource):
            input_source.discard_pending_input()
        elif isinstance(input_source, KeyboardCommandSource):
            input_source.start()

        with torch.no_grad():
            while True:
                loop_start = time.perf_counter()
                low_state, updates, received_at = latest.snapshot()
                if low_state is None:
                    if loop_start >= next_log_at:
                        print("[controller] waiting for first lowstate message...")
                        next_log_at = loop_start + args.log_period
                    time.sleep(min(args.control_dt, 0.01))
                    continue
                health = _state_health(low_state, received_at, loop_start)
                sample = stream.update(tick=health.tick, now_s=loop_start,
                                       age_s=health.age_s, valid=_valid_control_state(health))
                if sample.reset:
                    if args.hardware:
                        raise RuntimeError(sample.reason)
                    supervisor.reset(sample.control_s)
                    builder.reset()
                    if animation is not None:
                        animation.reset()
                    walking_command.zero_()
                    walking_targets = None
                    last_animation_targets = None
                    if input_source is not None:
                        input_source.neutralize()
                        input_source.advance_epoch(supervisor.epoch)
                        keyboard_epoch = supervisor.epoch
                        input_source.set_movement_enabled(False)
                    print(f"[controller] {sample.reason}; playback canceled, waiting for fresh state.")
                if not sample.ready:
                    if input_source is not None and stream.suspended:
                        input_source.drain_events()
                        input_source.neutralize()
                    time.sleep(min(args.control_dt, .005))
                    continue
                control_now = sample.control_s
                if input_source is not None:
                    events = input_source.poll() if isinstance(input_source, JoyConCommandSource) else input_source.drain_events()
                    for event in events:
                        if event.key == "m" and animation is None:
                            print("[teleop] M ignored: pass --action NAME or --animation-bundle to enable an action.")
                            continue
                        if supervisor.event(event.key, control_now, event.epoch):
                            if supervisor.state is AnimationState.RAMP_TO_ZERO:
                                walking_command = input_source.snapshot()
                                input_source.neutralize()
                                input_source.set_movement_enabled(False)

                control = supervisor.step(control_now, health)
                if control.state is not reported_state:
                    print(f"[teleop] {reported_state.value} -> {control.state.value} (control time {control_now:.2f}s)")
                    reported_state = control.state
                if input_source is not None and control.epoch != keyboard_epoch:
                    input_source.advance_epoch(control.epoch)
                    keyboard_epoch = control.epoch
                if input_source is not None:
                    input_source.set_movement_enabled(control.state is AnimationState.WALK)
                if control.reset_walking_runtime:
                    builder.reset()
                if control.reset_animation_runtime and animation is not None:
                    animation.reset()

                if control.state is AnimationState.WALK and input_source is not None:
                    walking_command = input_source.snapshot()
                zero_command = torch.zeros_like(walking_command)
                active_command = walking_command * control.command_scale if control.state is AnimationState.RAMP_TO_ZERO else zero_command
                if control.state in {AnimationState.WALK, AnimationState.RAMP_TO_ZERO, AnimationState.SETTLE, AnimationState.RETURN}:
                    if control.state is AnimationState.WALK:
                        active_command = walking_command
                    obs = builder.build(low_state, active_command)
                    raw_action = extract_action_tensor(bundle.policy(obs))
                    if raw_action.shape != (1, 12) or not torch.isfinite(raw_action).all():
                        raise ValueError("walking policy produced invalid action")
                    builder.update_last_action(raw_action)
                    walking_targets = action_adapter(raw_action)
                if walking_targets is None:
                    raise RuntimeError("walking targets unavailable")
                if control.state is AnimationState.ANIMATE:
                    assert animation is not None and control.animation_elapsed_s is not None
                    animation_targets = animation.infer(low_state, control.animation_elapsed_s).unsqueeze(0)
                    last_animation_targets = animation_targets
                    joint_targets = torch.lerp(walking_targets, animation_targets, control.animation_blend)
                elif control.state is AnimationState.RETURN:
                    # ``animation_blend`` decays from the final animation target to zero-command walking.
                    if animation is None or last_animation_targets is None:
                        raise RuntimeError("animation runtime missing during return")
                    joint_targets = torch.lerp(walking_targets, last_animation_targets, control.animation_blend)
                else:
                    joint_targets = walking_targets
                if joint_targets.shape != (1, 12) or not torch.isfinite(joint_targets).all():
                    raise ValueError("controller produced invalid joint targets")
                for policy_joint_idx, motor_idx in enumerate(GO2_JOINT_IDS_MAP):
                    low_cmd.motor_cmd[motor_idx].q = float(joint_targets[0, policy_joint_idx])
                    low_cmd.motor_cmd[motor_idx].dq = 0.0
                    low_cmd.motor_cmd[motor_idx].kp = stiffness[policy_joint_idx]
                    low_cmd.motor_cmd[motor_idx].kd = damping[policy_joint_idx]
                    low_cmd.motor_cmd[motor_idx].tau = 0.0
                low_cmd.crc = crc.Crc(low_cmd)
                publisher.Write(low_cmd)

                if loop_start >= next_log_at:
                    action_norm = float(torch.linalg.norm(raw_action.reshape(-1)).cpu())
                    print(
                        "[controller] updates={} action_norm={:.3f} q0={:+.3f} q1={:+.3f} q2={:+.3f}".format(
                            updates,
                            action_norm,
                            float(joint_targets[0, 0]),
                            float(joint_targets[0, 1]),
                            float(joint_targets[0, 2]),
                        )
                    )
                    next_log_at = loop_start + args.log_period

                elapsed = time.perf_counter() - loop_start
                remaining = args.control_dt - elapsed
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        print("\nStopping closed-loop controller.")
    finally:
        if took_over:
            print(f"[hardware] damping actuators (kp=0, kd={args.damp_kd:.1f})...")
            try:
                publish_damp(publisher, crc, low_cmd, kd=args.damp_kd)
                print("[hardware] damp commands sent.")
            except Exception as exc:
                print(f"[hardware] damp publish failed: {exc}")
        if isinstance(input_source, KeyboardCommandSource):
            input_source.stop()
        bundle.close()
    return 0


def _state_health(low_state: LowState_, received_at: float, now_s: float) -> StateHealth:
    return StateHealth(
        tick=int(low_state.tick),
        age_s=max(0.0, now_s - received_at),
        quaternion_wxyz=tuple(float(x) for x in low_state.imu_state.quaternion[:4]),
        joint_positions=tuple(float(low_state.motor_state[i].q) for i in GO2_JOINT_IDS_MAP),
        joint_velocities=tuple(float(low_state.motor_state[i].dq) for i in GO2_JOINT_IDS_MAP),
        gyro=tuple(float(x) for x in low_state.imu_state.gyroscope[:3]),
    )


def _valid_control_state(health: StateHealth) -> bool:
    if (
        len(health.quaternion_wxyz) != 4
        or len(health.gyro) != 3
        or len(health.joint_positions) != 12
        or len(health.joint_velocities) != 12
    ):
        return False
    values = (*health.quaternion_wxyz, *health.joint_positions, *health.joint_velocities, *health.gyro)
    norm = math.sqrt(sum(value * value for value in health.quaternion_wxyz))
    return (
        health.age_s <= AnimationSupervisor.MAX_STATE_AGE_S
        and all(math.isfinite(value) for value in values)
        and abs(norm - 1.0) <= 0.05
    )


if __name__ == "__main__":
    raise SystemExit(main())
