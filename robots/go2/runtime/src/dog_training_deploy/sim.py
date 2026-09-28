from __future__ import annotations

import os
from pathlib import Path
from types import ModuleType, SimpleNamespace

UNITREE_MUJOCO_ENV = "UNITREE_MUJOCO_ROOT"

FLAT_SCENE_XML = """\
<mujoco model="go2 flat scene">
  <include file="{go2_xml}"/>

  <statistic center="0 0 0.1" extent="0.8"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>

  <asset>
    <texture
      type="skybox"
      builtin="gradient"
      rgb1="0.3 0.5 0.7"
      rgb2="0 0 0"
      width="512"
      height="3072"
    />
    <texture
      type="2d"
      name="groundplane"
      builtin="checker"
      mark="edge"
      rgb1="0.2 0.3 0.4"
      rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8"
      width="300"
      height="300"
    />
    <material
      name="groundplane"
      texture="groundplane"
      texuniform="true"
      texrepeat="5 5"
      reflectance="0.2"
    />
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>
"""


def find_unitree_mujoco_root(explicit: Path | None = None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        _require_mujoco_root(root)
        return root

    env = os.environ.get(UNITREE_MUJOCO_ENV)
    if env:
        root = Path(env).expanduser().resolve()
        _require_mujoco_root(root)
        return root

    for parent in Path(__file__).resolve().parents:
        candidate = parent / "third_party" / "unitree_mujoco"
        if _looks_like_mujoco_root(candidate):
            return candidate

    cwd_candidate = Path.cwd() / "third_party" / "unitree_mujoco"
    if _looks_like_mujoco_root(cwd_candidate):
        return cwd_candidate.resolve()

    raise FileNotFoundError(
        "Could not find unitree_mujoco. Pass --mujoco-root or set "
        f"{UNITREE_MUJOCO_ENV}."
    )


def _looks_like_mujoco_root(path: Path) -> bool:
    return (path / "simulate_python" / "unitree_sdk2py_bridge.py").is_file()


def _require_mujoco_root(root: Path) -> None:
    if not _looks_like_mujoco_root(root):
        raise FileNotFoundError(
            f"{root} does not look like unitree_mujoco "
            "(missing simulate_python/unitree_sdk2py_bridge.py)"
        )


def go2_robot_dir(mujoco_root: Path) -> Path:
    return mujoco_root / "unitree_robots" / "go2"


def builtin_scene_path(mujoco_root: Path, name: str) -> Path:
    path = go2_robot_dir(mujoco_root) / name
    if not path.is_file():
        raise FileNotFoundError(f"Scene file not found: {path}")
    return path


def write_flat_scene(mujoco_root: Path, dest: Path) -> Path:
    go2_dir = go2_robot_dir(mujoco_root)
    go2_xml = go2_dir / "go2.xml"
    if not go2_xml.is_file():
        raise FileNotFoundError(f"Go2 model not found: {go2_xml}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        FLAT_SCENE_XML.format(go2_xml=_go2_include_for_scene(go2_dir, dest.parent))
    )
    return dest


def _go2_include_for_scene(go2_dir: Path, scene_dir: Path) -> str:
    """Return a ``go2.xml`` include path whose ``meshdir`` still resolves.

    MuJoCo resolves ``<compiler meshdir>`` relative to the top-level XML. A
    scene in ``/tmp`` that includes the original ``go2.xml`` looks for
    ``base_0.obj`` next to that file instead of in ``assets/``. Unitree's own
    scenes work because they live beside ``go2.xml``.
    """

    if scene_dir.resolve() == go2_dir.resolve():
        return "go2.xml"

    assets_dir = (go2_dir / "assets").resolve()
    go2_text = (go2_dir / "go2.xml").read_text()
    old = 'meshdir="assets"'
    if old not in go2_text:
        raise ValueError(
            f"{go2_dir / 'go2.xml'} is missing {old}; cannot relocate the flat scene"
        )
    local_go2 = scene_dir / "go2.xml"
    local_go2.write_text(
        go2_text.replace(old, f'meshdir="{assets_dir.as_posix()}"', 1)
    )
    return "go2.xml"


def make_bridge_config(
    *,
    scene: Path,
    domain_id: int,
    interface: str,
    use_joystick: bool,
    print_scene_information: bool = True,
    simulate_dt: float = 0.005,
    viewer_dt: float = 0.02,
) -> SimpleNamespace:
    return SimpleNamespace(
        ROBOT="go2",
        ROBOT_SCENE=str(scene.resolve()),
        DOMAIN_ID=domain_id,
        INTERFACE=interface,
        USE_JOYSTICK=int(use_joystick),
        JOYSTICK_TYPE="xbox",
        JOYSTICK_DEVICE=0,
        PRINT_SCENE_INFORMATION=print_scene_information,
        ENABLE_ELASTIC_BAND=False,
        SIMULATE_DT=simulate_dt,
        VIEWER_DT=viewer_dt,
    )


def install_bridge_config(config: SimpleNamespace) -> ModuleType:
    """Publish a `config` module before importing the Unitree Python bridge."""

    import sys

    module = ModuleType("config")
    for name, value in vars(config).items():
        setattr(module, name, value)
    sys.modules["config"] = module
    return module


def make_ticked_bridge(bridge_cls, mj_model, mj_data):
    """Create a Unitree bridge with per-step PD and simulated LowState ticks.

    The vendor bridge leaves ``LowState.tick`` at zero. The tick is derived
    solely from MuJoCo time, so a frozen simulation deliberately emits a frozen
    tick. The controller waits for progress and cancels interrupted playback.
    Ticks encode simulated milliseconds, matching the Go2 tick unit.
    """

    class TickedBridge(bridge_cls):
        def __init__(self, model, data) -> None:
            from threading import Lock
            self._command_lock = Lock()
            self._motor_command = None
            self._last_physics_time = float(data.time)
            self._joint_qadr = tuple(int(model.jnt_qposadr[int(j)]) for j in model.actuator_trnid[:, 0])
            self._joint_vadr = tuple(int(model.jnt_dofadr[int(j)]) for j in model.actuator_trnid[:, 0])
            super().__init__(model, data)

        def LowCmdHandler(self, msg) -> None:
            # DDS sends position/velocity targets and PD gains, not held torque.
            # Cache an immutable copy; the physics thread closes the PD loop.
            command = tuple((float(m.q), float(m.dq), float(m.kp),
                             float(m.kd), float(m.tau))
                            for m in msg.motor_cmd[:self.num_motor])
            with self._command_lock:
                self._motor_command = command

        def apply_low_command(self) -> None:
            """Called immediately before every physics step by the launcher."""
            with self._command_lock:
                if float(self.mj_data.time) < self._last_physics_time:
                    self._motor_command = None
                    self.mj_data.ctrl[:] = 0.0
                command = self._motor_command
                self._last_physics_time = float(self.mj_data.time)
            if command is not None:
                for i, (q, dq, kp, kd, tau) in enumerate(command):
                    # Read current integration state: sensordata may still describe
                    # the preceding step when mj_step has advanced qpos/qvel.
                    self.mj_data.ctrl[i] = (tau + kp * (q - self.mj_data.qpos[self._joint_qadr[i]])
                                          + kd * (dq - self.mj_data.qvel[self._joint_vadr[i]]))

        def PublishLowState(self) -> None:
            simulated_tick = int(round(float(self.mj_data.time) * 1000))
            self.low_state.tick = simulated_tick
            super().PublishLowState()

    return TickedBridge(mj_model, mj_data)
