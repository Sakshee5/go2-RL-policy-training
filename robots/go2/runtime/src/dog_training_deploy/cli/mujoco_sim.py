from __future__ import annotations

import argparse
import sys
import tempfile
import threading
import time
from pathlib import Path

from dog_training_deploy.sim import (
    builtin_scene_path,
    find_unitree_mujoco_root,
    install_bridge_config,
    make_bridge_config,
    make_ticked_bridge,
    write_flat_scene,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch Unitree MuJoCo with project-owned sim settings."
    )
    parser.add_argument(
        "--mujoco-root",
        type=Path,
        default=None,
        help="Path to unitree_mujoco. Defaults to third_party/unitree_mujoco.",
    )
    parser.add_argument(
        "--scene",
        choices=("flat", "obstacles", "terrain"),
        default="flat",
        help="Built-in Go2 scene. 'flat' is generated locally; the others use "
        "unmodified files from unitree_mujoco.",
    )
    parser.add_argument(
        "--scene-xml",
        type=Path,
        default=None,
        help="Explicit MuJoCo XML path. Overrides --scene.",
    )
    parser.add_argument("--domain-id", type=int, default=1)
    parser.add_argument("--interface", default="lo")
    parser.add_argument(
        "--joystick",
        action="store_true",
        help="Enable the Unitree gamepad bridge (requires a connected pad).",
    )
    parser.add_argument(
        "--quiet-scene",
        action="store_true",
        help="Do not print Unitree link/joint/sensor tables at startup.",
    )
    return parser.parse_args()


def _resolve_scene(args: argparse.Namespace, mujoco_root: Path) -> Path:
    if args.scene_xml is not None:
        scene = args.scene_xml.expanduser().resolve()
        if not scene.is_file():
            raise FileNotFoundError(f"Scene file not found: {scene}")
        return scene
    if args.scene == "flat":
        dest = Path(tempfile.mkdtemp(prefix="dog-training-go2-")) / "scene_flat.xml"
        return write_flat_scene(mujoco_root, dest)
    names = {"obstacles": "scene.xml", "terrain": "scene_terrain.xml"}
    return builtin_scene_path(mujoco_root, names[args.scene])


def main() -> int:
    args = parse_args()
    mujoco_root = find_unitree_mujoco_root(args.mujoco_root)
    simulate_python = mujoco_root / "simulate_python"
    scene = _resolve_scene(args, mujoco_root)

    install_bridge_config(
        make_bridge_config(
            scene=scene,
            domain_id=args.domain_id,
            interface=args.interface,
            use_joystick=args.joystick,
            print_scene_information=not args.quiet_scene,
        )
    )
    sys.path.insert(0, str(simulate_python))

    import mujoco
    import mujoco.viewer
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py_bridge import UnitreeSdk2Bridge

    import config as bridge_config

    locker = threading.Lock()
    mj_model = mujoco.MjModel.from_xml_path(bridge_config.ROBOT_SCENE)
    mj_data = mujoco.MjData(mj_model)
    viewer = mujoco.viewer.launch_passive(mj_model, mj_data)
    mj_model.opt.timestep = bridge_config.SIMULATE_DT
    time.sleep(0.2)

    def simulation_thread() -> None:
        ChannelFactoryInitialize(bridge_config.DOMAIN_ID, bridge_config.INTERFACE)
        unitree = make_ticked_bridge(UnitreeSdk2Bridge, mj_model, mj_data)
        if bridge_config.USE_JOYSTICK:
            unitree.SetupJoystick(device_id=0, js_type=bridge_config.JOYSTICK_TYPE)
        if bridge_config.PRINT_SCENE_INFORMATION:
            unitree.PrintSceneInformation()
        while viewer.is_running():
            step_start = time.perf_counter()
            with locker:
                unitree.apply_low_command()
                mujoco.mj_step(mj_model, mj_data)
            remaining = mj_model.opt.timestep - (time.perf_counter() - step_start)
            if remaining > 0:
                time.sleep(remaining)

    def viewer_thread() -> None:
        while viewer.is_running():
            with locker:
                viewer.sync()
            time.sleep(bridge_config.VIEWER_DT)

    print(
        "Unitree MuJoCo sim: "
        f"scene={scene} domain={bridge_config.DOMAIN_ID} "
        f"interface={bridge_config.INTERFACE}"
    )
    threads = [
        threading.Thread(target=viewer_thread, daemon=True),
        threading.Thread(target=simulation_thread, daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
