"""Explicit headless DDS integration check; never connects to robot hardware.

Verify hold/release, selected action playback, and stream recovery through the real controller
so simulated command delivery failures cannot pass as successful policy inference.
"""
from __future__ import annotations

import argparse
import errno
import importlib.util
import json
import os
from pathlib import Path
import pty
import selectors
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-id", type=int, default=121)
    parser.add_argument("--duration", type=float, default=35.0, help="Wall seconds after first LowCmd; default 35")
    parser.add_argument("--output", type=Path, default=Path("outputs/validation/dds-loopback.json"))
    parser.add_argument("--gait", default="trot-v3", choices=("trot-v3", "pace-v3", "bound-v1", "pronk-v3"))
    parser.add_argument("--action", default="marking", choices=("marking", "tap"))
    args = parser.parse_args()
    if not 1 <= args.domain_id <= 230:
        parser.error("Use a nonzero isolated simulation domain in [1, 230]")
    if args.duration < 30:
        parser.error("At least 30 seconds are required for playback and reset checks")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from go2_description import repository_root
    root = repository_root()
    os.environ.setdefault("CYCLONEDDS_HOME", str(root / "third_party/cyclonedds/install"))
    import mujoco
    from dog_training_deploy.sim import (
        find_unitree_mujoco_root, install_bridge_config, make_bridge_config,
        make_ticked_bridge, write_flat_scene,
    )
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_suffix(".log")
    vendor = find_unitree_mujoco_root()
    with tempfile.TemporaryDirectory(prefix="go2-dds-loopback-") as temporary:
        scene = write_flat_scene(vendor, Path(temporary) / "scene.xml")
        install_bridge_config(make_bridge_config(
            scene=scene, domain_id=args.domain_id, interface="lo", use_joystick=False,
            print_scene_information=False, simulate_dt=0.005,
        ))
        # The vendored bridge is a standalone source module, not a Python package.
        # Load its explicit file without adding any checkout to sys.path.
        spec = importlib.util.spec_from_file_location("unitree_sdk2py_bridge", vendor / "simulate_python/unitree_sdk2py_bridge.py")
        bridge_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge_module)
        ChannelFactoryInitialize(args.domain_id, "lo")
        model = mujoco.MjModel.from_xml_path(str(scene))
        model.opt.timestep = 0.005
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        bridge = make_ticked_bridge(bridge_module.UnitreeSdk2Bridge, model, data)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["PYTHONUNBUFFERED"] = "1"
        command = [
            sys.executable, "-I", "-u", str(root / "tests/integration/dds_keyboard_driver.py"),
            "--teleop", "--action", args.action, "--action-cycles", "1",
            "--gait", str(root / f"robots/go2/configs/{args.gait}.yaml"),
            "--domain-id", str(args.domain_id), "--interface", "lo", "--device", "cpu", "--log-period", ".5",
        ]
        master, slave = pty.openpty()
        proc = subprocess.Popen(command, cwd=temporary, stdin=slave, stdout=slave, stderr=slave,
                                env=env, start_new_session=True, close_fds=True)
        os.close(slave)
        selector = selectors.DefaultSelector()
        selector.register(master, selectors.EVENT_READ)
        chunks = []

        def drain(timeout=0):
            for _, _ in selector.select(timeout):
                try:
                    chunk = os.read(master, 65536)
                except OSError as error:
                    if error.errno != errno.EIO:
                        raise
                    chunk = b""
                if chunk:
                    chunks.append(chunk.decode(errors="replace"))

        started = None
        returned_at = None
        paused_at = None
        reset_at = None
        sent_mark = False
        sent_walk = False
        released_walk = False
        movement_x = None
        forward_displacement = None
        first_fall = None
        max_tilt = 0.0
        min_z = float("inf")
        nonfoot = 0
        max_nonfoot_force = 0.0
        ticks = []
        error_message = None
        try:
            gate_start = time.monotonic()
            while bridge._motor_command is None and time.monotonic() - gate_start < 15:
                drain(0.02)
                if proc.poll() is not None:
                    raise RuntimeError("controller exited before publishing LowCmd")
            if bridge._motor_command is None:
                raise RuntimeError("controller never published LowCmd before gate timeout")
            started = time.monotonic()
            while time.monotonic() - started < args.duration:
                elapsed = time.monotonic() - started
                drain()
                if proc.poll() is not None:
                    raise RuntimeError("controller exited during physics playback")
                live = "".join(chunks)
                if "RETURN -> WALK" in live and returned_at is None:
                    returned_at = elapsed
                if not sent_walk and data.time >= 2:
                    os.write(master, b"w down\n")
                    sent_walk = True
                    movement_x = float(data.qpos[0])
                if sent_walk and not released_walk and data.time >= 4:
                    os.write(master, b"w up\n")
                    released_walk = True
                    forward_displacement = float(data.qpos[0]) - movement_x
                if released_walk and not sent_mark and data.time >= 6:
                    os.write(master, b"m down\nm up\n")
                    sent_mark = True
                if returned_at is not None and paused_at is None and elapsed - returned_at >= 0.5:
                    time.sleep(0.25)
                    paused_at = time.monotonic() - started
                # Resume first, so stale-stream and backwards-tick resets are both observed.
                if paused_at is not None and reset_at is None and elapsed - paused_at >= 0.4:
                    mujoco.mj_resetDataKeyframe(model, data, 0)
                    mujoco.mj_forward(model, data)
                    reset_at = elapsed
                bridge.apply_low_command()
                mujoco.mj_step(model, data)
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
                max_tilt = max(max_tilt, float(np.arccos(np.clip(rotation[8], -1, 1))))
                min_z = min(min_z, float(data.qpos[2]))
                ticks.append(int(bridge.low_state.tick))
                nonfoot_this_step = False
                for index, contact in enumerate(data.contact):
                    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom)) or "" for geom in (contact.geom1, contact.geom2)]
                    if "floor" in names and not any(name in {"FL", "FR", "RL", "RR"} for name in names):
                        force = np.zeros(6)
                        mujoco.mj_contactForce(model, data, index, force)
                        max_nonfoot_force = max(max_nonfoot_force, float(np.linalg.norm(force[:3])))
                        nonfoot_this_step = True
                nonfoot += int(nonfoot_this_step)
                if first_fall is None and (max_tilt >= 1.0 or min_z <= .18 or nonfoot):
                    first_fall = {"sim_time_s": float(data.time), "walk_requested": sent_walk,
                                  "walk_released": released_walk, "action_requested": sent_mark}
                time.sleep(0.005)
        except Exception as error:
            error_message = f"{type(error).__name__}: {error}"
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
            drain()
            selector.close()
            os.close(master)
        text = "".join(chunks)
        log.write_text(text)
        transitions = [line for line in text.splitlines() if line.startswith("[teleop] ") and " -> " in line]
        checks = {
            "physics_started_after_lowcmd": started is not None,
            "controller_exit_clean": proc.returncode == 0,
            "walk_key_sent": sent_walk,
            "release_key_sent": released_walk,
            "hold_command_observed": "[input] command=(0.5, 0.0, 0.0, 0.0, 0.0, 0.0)" in text,
            "release_zero_observed": "[input] command=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)" in text.split("[input] w up", 1)[-1] and "[input] w up" in text,
            "forward_motion_observed": forward_displacement is not None and forward_displacement > .1,
            "action_key_sent": sent_mark,
            "full_action_transition_observed": all(any(token in line for line in transitions) for token in (
                "WALK -> RAMP_TO_ZERO", "RAMP_TO_ZERO -> SETTLE", "SETTLE -> ANIMATE", "ANIMATE -> RETURN", "RETURN -> WALK")),
            "pause_injected": paused_at is not None,
            "physics_reset_injected": reset_at is not None,
            "stalled_stream_reset_observed": "waiting for LowState progress; playback canceled" in text,
            "backwards_tick_reset_observed": "LowState tick reset; playback canceled" in text,
            "no_controller_exception": "Traceback" not in text and "RuntimeError:" not in text,
            "no_fall": max_tilt < 1.0 and min_z > 0.18 and nonfoot == 0,
        }
        result = {
            "passed": error_message is None and all(checks.values()), "checks": checks,
            "error": error_message, "command": command, "domain_id": args.domain_id,
            "gait": args.gait, "action": args.action, "forward_displacement_m": forward_displacement,
            "interface": "lo", "physics_dt_s": 0.005, "wall_duration_s": args.duration,
            "controller_returncode": proc.returncode, "supervisor_transitions": transitions,
            "first_fall": first_fall, "max_tilt_rad": max_tilt, "min_base_z_m": min_z if ticks else None,
            "nonfoot_contact_steps": nonfoot, "max_nonfoot_contact_force_n": max_nonfoot_force,
            "simulated_tick_range": [min(ticks), max(ticks)] if ticks else None,
            "log": str(log), "limitations": [
                "Simulation-only loopback using the deployment model; does not validate training/deployment model equivalence or robot hardware.",
                "No-fall smoke threshold: tilt < 1 rad, base height > 0.18 m, zero non-foot floor contacts.",
                "Pause and physical reset occur after complete action playback; old animation history is covered separately by unit tests.",
            ],
        }
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
