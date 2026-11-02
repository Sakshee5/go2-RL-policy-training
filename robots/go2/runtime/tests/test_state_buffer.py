"""Raw DDS samples retain their receive time and update count for both CLIs."""
import importlib
from concurrent.futures import ThreadPoolExecutor

import pytest


@pytest.fixture(params=['go2.state_buffer', 'cli.locomotion_controller', 'cli.locomotion_inference_dryrun'])
def buffer(request):
    module = importlib.import_module(f'dog_training_deploy.{request.param}')
    return module.LatestLowState()


def test_initial_snapshot_has_no_received_sample(buffer):
    assert buffer.snapshot() == (None, 0, 0.0)


def test_latest_sample_count_and_receive_time_are_captured_together(buffer, monkeypatch):
    import time
    first, second = object(), object()
    monkeypatch.setattr(time, 'perf_counter', lambda: 12.5)
    buffer.handle(first)
    snapshot = buffer.snapshot()
    assert snapshot == (first, 1, 12.5)
    monkeypatch.setattr(time, 'perf_counter', lambda: 13.)
    assert buffer.snapshot() == snapshot
    buffer.handle(second)
    assert buffer.snapshot() == (second, 2, 13.)
    assert snapshot == (first, 1, 12.5)


def test_concurrent_callbacks_do_not_lose_updates(buffer):
    samples = [object() for _ in range(100)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(buffer.handle, samples))
    latest, count, received_at = buffer.snapshot()
    assert latest in samples
    assert count == len(samples)
    assert received_at > 0
