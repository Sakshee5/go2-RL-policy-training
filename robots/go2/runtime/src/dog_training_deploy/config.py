from __future__ import annotations

import argparse
from dataclasses import dataclass

SIM_DOMAIN_ID = 1
SIM_INTERFACE = "lo"
HARDWARE_DOMAIN_ID = 0


@dataclass(frozen=True)
class ChannelConfig:
    """Connection settings for Unitree DDS topics."""

    domain_id: int = SIM_DOMAIN_ID
    interface: str = SIM_INTERFACE
    lowstate_topic: str = "rt/lowstate"
    lowcmd_topic: str = "rt/lowcmd"


def add_channel_arguments(parser: argparse.ArgumentParser) -> None:
    """Add DDS channel arguments. Sim defaults unless ``--hardware`` is set."""

    parser.add_argument(
        "--hardware",
        action="store_true",
        help="Talk to a real Go2 (DDS domain 0). Requires --interface <nic>.",
    )
    parser.add_argument(
        "--domain-id",
        type=int,
        default=None,
        help="DDS domain id. Default: 0 with --hardware, otherwise 1.",
    )
    parser.add_argument(
        "--interface",
        default=None,
        help="Network interface for DDS. Default: lo in simulation; required with --hardware.",
    )


def channel_config_from_args(args: argparse.Namespace) -> ChannelConfig:
    hardware = bool(getattr(args, "hardware", False))
    domain_id = args.domain_id
    interface = args.interface

    if hardware:
        if not interface:
            raise SystemExit(
                "--hardware requires --interface <nic> "
                "(the Ethernet device connected to the robot, e.g. eth0 or enp2s0)."
            )
        if interface == SIM_INTERFACE:
            raise SystemExit("--hardware cannot use interface 'lo'; pass the robot Ethernet NIC.")
        return ChannelConfig(
            domain_id=HARDWARE_DOMAIN_ID if domain_id is None else domain_id,
            interface=interface,
        )

    return ChannelConfig(
        domain_id=SIM_DOMAIN_ID if domain_id is None else domain_id,
        interface=SIM_INTERFACE if not interface else interface,
    )
