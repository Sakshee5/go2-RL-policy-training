"""Explicit tap-count CLI behavior, specified before implementation."""

import importlib.util
import sys
import pytest
from go2_description import repository_root


def load_cli():
    spec = importlib.util.spec_from_file_location(
        "tap_evaluation_cli",
        repository_root() / "evaluation/go2/evaluate_go2_marking.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluator_runs_the_requested_ten_taps(monkeypatch, tmp_path):
    cli = load_cli()
    measured = {}

    def evaluate(*args, **kwargs):
        measured.update(kwargs)
        return {"episodes": [], "report": {"accepted": True}}

    monkeypatch.setattr(cli, "run_native_evaluation", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--zero-correction",
            "--task",
            "tap-cyclic",
            "--cycles",
            "10",
            "--output",
            str(tmp_path / "report.json"),
        ],
    )
    assert cli.main() == 0
    assert measured["timing"].cycle_count == 10
    assert measured["timing"].episode_duration_s == pytest.approx(10.35)
    assert measured["env_cfg"].actions["correction"].timing == measured["timing"]


@pytest.mark.parametrize(
    "task,count",
    [("tap-cyclic", "0"), ("tap-cyclic", "-1"), ("tap", "3"), ("marking", "3")],
)
def test_evaluator_rejects_invalid_cycle_requests(monkeypatch, tmp_path, task, count):
    cli = load_cli()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--zero-correction",
            "--task",
            task,
            "--cycles",
            count,
            "--output",
            str(tmp_path / "report.json"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_checkpoint_evaluation_uses_saved_scale_not_current_task_default(
    monkeypatch, tmp_path
):
    cli = load_cli()
    measured = {}
    (tmp_path / "env.yaml").write_text(
        "actions:\n  correction:\n    action_scale: 0.25\n    timing:\n      source_duration: 1.9\n      time_scale: 1.0\n      loop_start_s: 0.6\n      loop_end_s: 1.4\n      cycle_count: 7\n"
    )
    monkeypatch.setattr(cli, "load_checkpoint_actor", lambda *args: object())

    def evaluate(*args, **kwargs):
        measured.update(kwargs)
        return {"episodes": [], "report": {"accepted": True}}

    monkeypatch.setattr(cli, "run_native_evaluation", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--checkpoint",
            str(tmp_path / "model.pt"),
            "--agent-config",
            str(tmp_path / "agent.yaml"),
            "--task",
            "tap-cyclic",
            "--cycles",
            "10",
            "--output",
            str(tmp_path / "report.json"),
        ],
    )
    cli.main()
    assert measured["env_cfg"].actions["correction"].action_scale == 0.25


def test_checkpoint_evaluation_uses_saved_cycle_count(monkeypatch, tmp_path):
    cli = load_cli()
    measured = {}
    (tmp_path / "env.yaml").write_text(
        "actions:\n  correction:\n    action_scale: 0.4\n    timing:\n      source_duration: 1.9\n      time_scale: 1.0\n      loop_start_s: 0.6\n      loop_end_s: 1.4\n      cycle_count: 7\n"
    )
    monkeypatch.setattr(cli, "load_checkpoint_actor", lambda *args: object())

    def evaluate(*args, **kwargs):
        measured.update(kwargs)
        return {"episodes": [], "report": {"accepted": True}}

    monkeypatch.setattr(cli, "run_native_evaluation", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--checkpoint",
            str(tmp_path / "model.pt"),
            "--agent-config",
            str(tmp_path / "agent.yaml"),
            "--task",
            "tap-cyclic",
            "--output",
            str(tmp_path / "report.json"),
        ],
    )
    assert cli.main() == 0
    assert measured["timing"].cycle_count == 7
    assert measured["env_cfg"].episode_length_s == pytest.approx(
        measured["timing"].episode_duration_s
    )


@pytest.mark.parametrize("override,expected", [(None, 7), (3, 3)])
def test_bundle_evaluation_uses_exported_schedule(
    monkeypatch, tmp_path, override, expected
):
    import torch
    from robot_types.reference_policy import ReferencePlaybackCfg
    from go2_rl_skills_v1.tasks.go2.tap import TAP_REFERENCE
    from go2_rl_skills_v1.task_families.reference_tracking.export import (
        export_reference_policy,
    )

    timing = ReferencePlaybackCfg(
        source_duration=1.9,
        time_scale=1.0,
        loop_start_s=0.6,
        loop_end_s=1.4,
        cycle_count=7,
        cycle_hold_s=0.1,
    )
    bundle = export_reference_policy(
        torch.nn.Linear(56, 12),
        tmp_path / "bundle",
        TAP_REFERENCE,
        action_name="tap",
        timing=timing,
        playback_mode="cyclic",
        action_scale=0.4,
    )
    cli = load_cli()
    measured = {}

    def evaluate(*args, **kwargs):
        measured.update(kwargs)
        measured["reference"] = args[1]
        return {"episodes": [], "report": {"accepted": True}}

    monkeypatch.setattr(cli, "run_native_evaluation", evaluate)
    argv = [
        "evaluate",
        "--bundle",
        str(bundle),
        "--task",
        "tap-cyclic",
        "--output",
        str(tmp_path / "report.json"),
    ]
    if override is not None:
        argv += ["--cycles", str(override)]
    monkeypatch.setattr(sys, "argv", argv)
    assert cli.main() == 0
    assert measured["timing"].cycle_count == expected
    assert measured["timing"].cycle_hold_s == 0.1
    assert measured["env_cfg"].actions["correction"].timing == measured["timing"]
    assert measured["env_cfg"].actions["correction"].reference_path == str(
        bundle / "reference.npz"
    )
    assert measured["reference"] == bundle / "reference.npz"
