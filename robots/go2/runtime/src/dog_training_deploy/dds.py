from __future__ import annotations

from pathlib import Path

from unitree_sdk2py.core import channel as unitree_channel

from dog_training_deploy.config import HARDWARE_DOMAIN_ID, SIM_INTERFACE, ChannelConfig

REQUIRED_LIBDDSC_PREFIX = "libddsc.so.0.10"

# CycloneDDS 0.10.2 aborts on this host when the newer <Interfaces> form names
# the loopback device. The supported legacy element works for local simulation.
_LOOPBACK_CHANNEL_CONFIG = """<CycloneDDS><Domain Id=\"any\"><General><NetworkInterfaceAddress>lo</NetworkInterfaceAddress></General></Domain></CycloneDDS>"""


def loopback_channel_config() -> str:
    return _LOOPBACK_CHANNEL_CONFIG


def libddsc_path() -> Path:
    from cyclonedds.__library__ import library_path

    return Path(library_path).resolve()


def libddsc_soname() -> str:
    return libddsc_path().name


def require_unitree_cyclonedds() -> Path:
    """Refuse to join the robot's DDS domain unless libddsc is 0.10.x.

    CycloneDDS 11.x defaults to RTPS 2.5 and ephemeral participant ports. A
    participant using that stack on domain 0 wedges Go2 sport (tablet/remote
    die, dog stands in place) until reboot.
    """

    path = libddsc_path()
    soname = path.name
    if not path.is_file():
        raise SystemExit(
            f"CycloneDDS library missing: {path}. "
            "Run scripts/setup_cyclonedds.sh then "
            "`CYCLONEDDS_HOME=third_party/cyclonedds/install uv sync`."
        )
    if not soname.startswith(REQUIRED_LIBDDSC_PREFIX):
        raise SystemExit(
            "Hardware DDS requires CycloneDDS 0.10.2 (Go2 firmware), "
            f"but this venv is linked to {soname} at {path}. "
            "Do not join domain 0 until that is fixed."
        )
    return path


def initialize_unitree_dds(config: ChannelConfig, *, hardware: bool = False) -> None:
    if hardware or (
        config.domain_id == HARDWARE_DOMAIN_ID and config.interface != SIM_INTERFACE
    ):
        path = require_unitree_cyclonedds()
        print(f"[dds] {path.name} ({path})")
    if not hardware and config.interface == SIM_INTERFACE:
        unitree_channel.ChannelConfigHasInterface = loopback_channel_config()
    unitree_channel.ChannelFactoryInitialize(config.domain_id, config.interface)
