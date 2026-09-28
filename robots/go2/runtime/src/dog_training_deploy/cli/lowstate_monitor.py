from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from threading import Lock

from dog_training_deploy.config import add_channel_arguments, channel_config_from_args
from dog_training_deploy.dds import initialize_unitree_dds
from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

GO2_JOINT_NAMES = (
    "FR_hip",
    "FR_thigh",
    "FR_calf",
    "FL_hip",
    "FL_thigh",
    "FL_calf",
    "RR_hip",
    "RR_thigh",
    "RR_calf",
    "RL_hip",
    "RL_thigh",
    "RL_calf",
)


@dataclass(slots=True)
class StateSnapshot:
    updates: int
    tick: int
    first_joint_pos: float
    first_joint_vel: float
    mean_abs_leg_vel: float
    imu_quat_w: float
    imu_gyro_z: float
    power_v: float
    power_a: float
    bms_soc: int
    foot_force: tuple[int, int, int, int]
    joint_pos: tuple[float, ...]
    received_at: float


class LowStateMonitor:
    """Tracks the latest low-level state arriving over DDS."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._updates = 0
        self._latest: StateSnapshot | None = None

    def handle(self, msg: LowState_) -> None:
        leg_velocities = [abs(msg.motor_state[i].dq) for i in range(len(GO2_JOINT_NAMES))]
        snapshot = StateSnapshot(
            updates=self._updates + 1,
            tick=int(msg.tick),
            first_joint_pos=msg.motor_state[0].q,
            first_joint_vel=msg.motor_state[0].dq,
            mean_abs_leg_vel=sum(leg_velocities) / len(leg_velocities),
            imu_quat_w=msg.imu_state.quaternion[0],
            imu_gyro_z=msg.imu_state.gyroscope[2],
            power_v=float(msg.power_v),
            power_a=float(msg.power_a),
            bms_soc=int(msg.bms_state.soc),
            foot_force=tuple(int(v) for v in msg.foot_force[:4]),
            joint_pos=tuple(float(msg.motor_state[i].q) for i in range(len(GO2_JOINT_NAMES))),
            received_at=time.perf_counter(),
        )
        with self._lock:
            self._updates = snapshot.updates
            self._latest = snapshot

    def snapshot(self) -> StateSnapshot | None:
        with self._lock:
            return self._latest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_channel_arguments(parser)
    parser.add_argument(
        "--period",
        type=float,
        default=0.5,
        help="How often to print a compact state summary in seconds",
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=None,
        help="Seconds to wait for the first LowState before exiting nonzero. "
        "Default: 10 with --hardware, otherwise unlimited.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="Print this many summaries after the first message, then exit 0. 0 means run until Ctrl-C.",
    )
    return parser.parse_args()


def _format_snapshot(snapshot: StateSnapshot, hz: float) -> str:
    if math.isnan(snapshot.first_joint_pos) or math.isnan(snapshot.first_joint_vel):
        return "[lowstate] received NaN values"
    joints = " ".join(
        f"{name}={pos:+.2f}" for name, pos in zip(GO2_JOINT_NAMES, snapshot.joint_pos)
    )
    foot = ",".join(str(v) for v in snapshot.foot_force)
    return (
        "[lowstate] updates={updates} hz={hz:.0f} tick={tick} "
        "FR_hip.q={first_joint_pos:+.3f} "
        "FR_hip.dq={first_joint_vel:+.3f} "
        "mean|dq|={mean_abs_leg_vel:.3f} "
        "imu.w={imu_quat_w:+.3f} "
        "gyro_z={imu_gyro_z:+.3f} "
        "V={power_v:.1f} A={power_a:.2f} soc={bms_soc} "
        "foot=[{foot}]\n"
        "          {joints}"
    ).format(
        updates=snapshot.updates,
        hz=hz,
        tick=snapshot.tick,
        first_joint_pos=snapshot.first_joint_pos,
        first_joint_vel=snapshot.first_joint_vel,
        mean_abs_leg_vel=snapshot.mean_abs_leg_vel,
        imu_quat_w=snapshot.imu_quat_w,
        imu_gyro_z=snapshot.imu_gyro_z,
        power_v=snapshot.power_v,
        power_a=snapshot.power_a,
        bms_soc=snapshot.bms_soc,
        foot=foot,
        joints=joints,
    )


def _wait_seconds(args: argparse.Namespace) -> float | None:
    if args.wait is not None:
        if args.wait < 0:
            raise ValueError("--wait must be >= 0 (0 means wait forever)")
        return None if args.wait == 0 else args.wait
    if args.hardware:
        return 10.0
    return None


def main() -> int:
    """Subscribe to Unitree low-state and print compact Go2 summaries."""

    args = parse_args()
    if args.period <= 0:
        raise ValueError("--period must be positive")
    if args.samples < 0:
        raise ValueError("--samples must be >= 0")

    config = channel_config_from_args(args)
    wait_s = _wait_seconds(args)
    monitor = LowStateMonitor()

    initialize_unitree_dds(config, hardware=args.hardware)
    subscriber = ChannelSubscriber(config.lowstate_topic, LowState_)
    subscriber.Init(monitor.handle, 10)

    print(
        f"Listening on {config.lowstate_topic} "
        f"(domain={config.domain_id}, interface={config.interface})"
    )

    started_at = time.perf_counter()
    prev_updates = 0
    prev_t = started_at
    printed = 0
    try:
        while True:
            snapshot = monitor.snapshot()
            now = time.perf_counter()
            if snapshot is None:
                if wait_s is not None and (now - started_at) >= wait_s:
                    print(f"[lowstate] no message after {wait_s:.1f}s; check domain/interface.")
                    return 1
                print("[lowstate] waiting for first message...")
            else:
                dt = now - prev_t
                hz = (snapshot.updates - prev_updates) / dt if dt > 0 else 0.0
                print(_format_snapshot(snapshot, hz))
                prev_updates = snapshot.updates
                prev_t = now
                printed += 1
                if args.samples and printed >= args.samples:
                    print(f"[lowstate] received {snapshot.updates} updates; probe ok.")
                    return 0
            time.sleep(args.period)
    except KeyboardInterrupt:
        print("\nStopping lowstate monitor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
