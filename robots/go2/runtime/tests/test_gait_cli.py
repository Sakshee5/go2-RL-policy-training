"""Gait selection through the public controller and inference interfaces."""

import importlib
from pathlib import Path

import pytest

from dog_training_deploy.go2.policy_config import load_policy_config, resolve_policy_config


@pytest.fixture(params=['locomotion_controller', 'locomotion_inference_dryrun'])
def cli(request):
    return importlib.import_module(f'dog_training_deploy.cli.{request.param}')


def test_gait_path_selects_bundle_relative_model(cli, tmp_path):
    gait = tmp_path / 'trot.yaml'
    gait.write_text('model: actor.ts\nobservation_adapter: go2_locomotion_v1\naction_adapter: go2_joint_position_v1\n')
    args = cli.parse_args(['--gait', str(gait)])
    config = resolve_policy_config(gait=args.gait, checkpoint=args.checkpoint)
    assert config.model == tmp_path / 'actor.ts'
    assert config.observation_adapter == 'go2_locomotion_v1'


def test_gait_and_checkpoint_are_mutually_exclusive(cli):
    with pytest.raises(SystemExit):
        cli.parse_args(['--gait', 'trot.yaml', '--checkpoint', 'actor.ts'])


def test_removed_policy_config_flag_is_rejected(cli):
    with pytest.raises(SystemExit):
        cli.parse_args(['--policy-config', 'trot.yaml'])


def test_help_documents_gait_path(cli, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(['--help'])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert '--gait' in help_text and '--policy-config' not in help_text


def test_controller_default_gait_and_checkpoint_override(monkeypatch):
    from dog_training_deploy.cli import locomotion_controller as controller
    from go2_description import repository_root

    class Loaded(Exception):
        pass

    paths = []

    def capture_load(checkpoint, **kwargs):
        paths.append(checkpoint)
        raise Loaded

    monkeypatch.setattr(controller, 'load_locomotion_policy', capture_load)
    for argv in ([], ['--checkpoint', '/tmp/direct.ts']):
        args = controller.parse_args(argv)
        monkeypatch.setattr(controller, 'parse_args', lambda: args)
        with pytest.raises(Loaded):
            controller.main()
        monkeypatch.undo()
        monkeypatch.setattr(controller, 'load_locomotion_policy', capture_load)
    assert paths == [repository_root() / 'policies/go2/trot/model_12596.ts', Path('/tmp/direct.ts')]


def test_dryrun_still_requires_explicit_selection():
    from dog_training_deploy.cli.locomotion_inference_dryrun import parse_args
    args = parse_args([])
    with pytest.raises(ValueError, match='--gait or --checkpoint'):
        resolve_policy_config(gait=args.gait, checkpoint=args.checkpoint)


def test_shared_resolver_rejects_conflicting_selection():
    with pytest.raises(ValueError, match='--gait or --checkpoint'):
        resolve_policy_config(gait='trot.yaml', checkpoint='actor.ts')


def test_removed_adapter_is_rejected(tmp_path):
    gait = tmp_path / 'old.yaml'
    gait.write_text('model: actor.ts\nobservation_adapter: go2_posture_v5\naction_adapter: go2_joint_position_v1\n')
    with pytest.raises(ValueError, match='observation_adapter'):
        load_policy_config(gait)


def test_installed_entrypoints_and_modules_have_no_old_aliases():
    from importlib.metadata import distribution
    from importlib.util import find_spec

    scripts = {entry.name: entry for entry in distribution('dog-training-deploy').entry_points if entry.group == 'console_scripts'}
    for suffix in ('controller', 'inference-dryrun'):
        assert f'dog-training-posture-{suffix}' not in scripts
        assert callable(scripts[f'dog-training-locomotion-{suffix}'].load())
    for module in ('cli.posture_controller', 'cli.posture_inference_dryrun', 'go2.posture_runtime'):
        assert find_spec(f'dog_training_deploy.{module}') is None


@pytest.mark.parametrize('gait,checkpoint', [('bound-v1', 22900), ('pronk-v3', 4995)])
def test_promoted_gait_loads_with_verified_provenance(gait, checkpoint):
    import hashlib
    import json
    import torch
    from go2_description import repository_root
    from dog_training_deploy.go2.locomotion_runtime import load_locomotion_policy

    config = load_policy_config(repository_root() / f'robots/go2/configs/{gait}.yaml')
    assert config.model.name == f'model_{checkpoint}.ts'
    provenance = json.loads((config.model.parent / 'provenance.json').read_text())
    assert hashlib.sha256(config.model.read_bytes()).hexdigest() == provenance['model_sha256']
    assert provenance['hardware_validated'] in (None, False)
    assert {p.name for p in config.model.parent.iterdir()} == {
        config.model.name, config.model.name + '.meta.json', 'provenance.json',
        f'model_{checkpoint}.pt',
    }
    assert hashlib.sha256(config.model.with_suffix('.ts.meta.json').read_bytes()).hexdigest() == provenance['metadata_sha256']
    training_checkpoint = config.model.with_suffix('.pt')
    assert hashlib.sha256(training_checkpoint.read_bytes()).hexdigest() == provenance['source_checkpoint_sha256']
    bundle = load_locomotion_policy(config.model, device='cpu')
    with torch.no_grad():
        output = bundle.policy(torch.zeros(1, 50))
    assert output.shape == (1, 12)
    assert torch.isfinite(output).all()
