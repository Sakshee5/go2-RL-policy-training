from dog_training_deploy.dds import loopback_channel_config


def test_loopback_uses_the_cyclonedds_010_legacy_interface_element():
    config = loopback_channel_config()

    assert "NetworkInterfaceAddress" in config
    assert ">lo<" in config
    assert "<Interfaces>" not in config
