from __future__ import annotations

import time

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
from unitree_sdk2py.utils.crc import CRC

from dog_training_deploy.go2.locomotion_runtime import LOWCMD_MOTOR_DIM

# kp=0, dq=0, q=0: velocity damping only. Small kd bleeds kinetic energy on exit.
HARDWARE_DAMP_KD = 2.0
DAMP_PUBLISH_DT_S = 0.002
DAMP_PUBLISH_DURATION_S = 1.5
SPORT_RELEASE_ATTEMPTS = 10
SPORT_RELEASE_SLEEP_S = 1.0
RPC_TIMEOUT_S = 5.0


def make_low_cmd() -> unitree_go_msg_dds__LowCmd_:
    cmd = unitree_go_msg_dds__LowCmd_()
    cmd.head[0] = 0xFE
    cmd.head[1] = 0xEF
    cmd.level_flag = 0xFF
    cmd.gpio = 0
    for i in range(LOWCMD_MOTOR_DIM):
        cmd.motor_cmd[i].mode = 0x01
        cmd.motor_cmd[i].q = 0.0
        cmd.motor_cmd[i].kp = 0.0
        cmd.motor_cmd[i].dq = 0.0
        cmd.motor_cmd[i].kd = 0.0
        cmd.motor_cmd[i].tau = 0.0
    return cmd


def apply_damp(cmd: LowCmd_, *, kd: float = HARDWARE_DAMP_KD) -> LowCmd_:
    """Zero command / kp, apply a small kd on every actuator."""

    for i in range(LOWCMD_MOTOR_DIM):
        cmd.motor_cmd[i].mode = 0x01
        cmd.motor_cmd[i].q = 0.0
        cmd.motor_cmd[i].dq = 0.0
        cmd.motor_cmd[i].tau = 0.0
        cmd.motor_cmd[i].kp = 0.0
        cmd.motor_cmd[i].kd = float(kd)
    return cmd


def publish_damp(
    publisher: ChannelPublisher,
    crc: CRC,
    cmd: LowCmd_,
    *,
    kd: float = HARDWARE_DAMP_KD,
    duration_s: float = DAMP_PUBLISH_DURATION_S,
    dt_s: float = DAMP_PUBLISH_DT_S,
) -> None:
    """Keep publishing a damp LowCmd so the robot actually receives the last mode."""

    apply_damp(cmd, kd=kd)
    deadline = time.perf_counter() + max(duration_s, dt_s)
    while time.perf_counter() < deadline:
        cmd.crc = crc.Crc(cmd)
        publisher.Write(cmd)
        time.sleep(dt_s)


def current_motion_mode(*, timeout_s: float = RPC_TIMEOUT_S) -> str | None:
    """Return the active motion-switcher mode name, or None if it cannot be read."""

    switcher = MotionSwitcherClient()
    switcher.SetTimeout(timeout_s)
    switcher.Init()
    code, result = switcher.CheckMode()
    if code != 0 or result is None:
        return None
    name = result.get("name")
    return str(name) if name else ""


def release_sport_mode(
    *,
    timeout_s: float = RPC_TIMEOUT_S,
    max_attempts: int = SPORT_RELEASE_ATTEMPTS,
) -> str:
    """Stand the robot down and release sport/AI mode so custom LowCmd can run.

    Follows the Unitree Go2 low-level example: StandDown + ReleaseMode until
    ``CheckMode`` reports an empty name. Returns the final mode name (empty
    string when released).
    """

    sport = SportClient()
    sport.SetTimeout(timeout_s)
    sport.Init()

    switcher = MotionSwitcherClient()
    switcher.SetTimeout(timeout_s)
    switcher.Init()

    last_name = "?"
    for attempt in range(1, max_attempts + 1):
        code, result = switcher.CheckMode()
        if code == 0 and result is not None:
            last_name = str(result.get("name") or "")
            if not last_name:
                print("[hardware] motion mode released; custom LowCmd is free to run.")
                return last_name
        else:
            last_name = f"<check failed code={code}>"

        print(
            f"[hardware] motion mode={last_name!r}; standing down and releasing "
            f"(attempt {attempt}/{max_attempts})"
        )
        stand_code = sport.StandDown()
        release_code, _ = switcher.ReleaseMode()
        print(f"[hardware] StandDown code={stand_code} ReleaseMode code={release_code}")
        time.sleep(SPORT_RELEASE_SLEEP_S)

    raise RuntimeError(
        f"Failed to release sport/motion mode after {max_attempts} attempts "
        f"(last mode={last_name!r})"
    )


def confirm_hardware_takeover() -> None:
    print(
        "WARNING: This will stand the robot down and disable sport mode so a "
        "custom controller can publish rt/lowcmd."
    )
    print("Give the dog clear space. Ctrl-C later damps all actuators (kp=0, small kd).")
    input("Press Enter to continue, or Ctrl-C to abort... ")
