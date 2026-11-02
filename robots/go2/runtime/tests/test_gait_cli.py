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
    gait.write_text('model: actor.ts\nobservation_adapter: go2_locomotion_v1\naction_adapter: go2_joint_position_v1\nphase_period_s: 0.6\ncommand_limits: {vx: [-0.75, 1.25], vy: [-0.4, 0.4], yaw: [-0.75, 0.75], pitch: [-0.3, 0.3], roll: [-0.2, 0.2], height: [-0.06, 0.06]}\n')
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
    gait.write_text('model: actor.ts\nobservation_adapter: go2_posture_v5\naction_adapter: go2_joint_position_v1\nphase_period_s: 0.6\ncommand_limits: {vx: [-0.75, 1.25], vy: [-0.4, 0.4], yaw: [-0.75, 0.75], pitch: [-0.3, 0.3], roll: [-0.2, 0.2], height: [-0.06, 0.06]}\n')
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


@pytest.mark.parametrize('gait', ['trot-v3', 'pace-v3', 'pronk-v3', 'bound-v1'])
def test_cli_uses_selected_limits_before_connecting_dds(cli, gait, monkeypatch):
    from go2_description import repository_root
    import torch

    path = repository_root() / f'robots/go2/configs/{gait}.yaml'
    args = cli.parse_args(['--gait', str(path), '--device', 'cpu',
                           '--command', '-2', '1', '1', '1', '1', '1'])
    monkeypatch.setattr(cli, 'parse_args', lambda: args)
    clamp = cli.clamp_command

    class ReachedCommand(Exception):
        pass

    def check_limits(command, limits):
        expected = [[0,1]] + [[0,0]]*5 if gait == 'bound-v1' else [
            [-.75,1.25], [-.4,.4], [-.75,.75], [-.3,.3], [-.2,.2], [-.06,.06]]
        torch.testing.assert_close(limits, torch.tensor(expected, dtype=torch.float32))
        if gait == 'bound-v1':
            assert clamp(command, limits).count_nonzero() == 0
            torch.testing.assert_close(clamp(torch.tensor([2.,1,1,1,1,1]), limits),
                                       torch.tensor([1.,0,0,0,0,0]))
        raise ReachedCommand

    monkeypatch.setattr(cli, 'clamp_command', check_limits)
    with pytest.raises(ReachedCommand):
        cli.main()
