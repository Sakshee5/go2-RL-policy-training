from pathlib import Path

import pytest
import yaml

from dog_training_deploy.cli.locomotion_controller import parse_args
from dog_training_deploy.go2.action_catalog import resolve_action_bundle
from dog_training_deploy.go2.animation_supervisor import AnimationState, AnimationSupervisor
from test_marking_supervisor import STANDING, health


def test_named_action_catalog_resolves_relative_bundle_without_action_specific_code(tmp_path):
    catalog = tmp_path / 'actions.yaml'
    catalog.write_text(yaml.safe_dump({'actions': {'tap': '../bundles/tap', 'wave': '../bundles/wave'}}))
    assert resolve_action_bundle('tap', catalog) == (tmp_path / '../bundles/tap').resolve()
    assert resolve_action_bundle('wave', catalog) == (tmp_path / '../bundles/wave').resolve()
    with pytest.raises(ValueError, match='Unknown action'):
        resolve_action_bundle('missing', catalog)


@pytest.mark.parametrize('payload', [{}, {'actions': []}, {'actions': {'tap': 7}}, {'actions': {}, 'other': 1}])
def test_action_catalog_rejects_malformed_data(tmp_path, payload):
    catalog = tmp_path / 'actions.yaml'
    catalog.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError):
        resolve_action_bundle('tap', catalog)


def test_action_cli_preserves_direct_bundle_and_selects_named_action():
    assert parse_args(['--animation-bundle', '/tmp/marking']).animation_bundle == Path('/tmp/marking')
    args = parse_args(['--action', 'tap', '--action-catalog', '/tmp/actions.yaml', '--action-cycles', '3'])
    assert args.action == 'tap'
    assert args.action_cycles == 3
    with pytest.raises(SystemExit):
        parse_args(['--action', 'tap', '--animation-bundle', '/tmp/tap'])
    with pytest.raises(SystemExit):
        parse_args(['--action-cycles', '0'])


def start(supervisor):
    assert supervisor.event('m', 0., supervisor.epoch)
    assert supervisor.step(.5, health(1)).state is AnimationState.SETTLE
    assert supervisor.step(.8, health(2)).state is AnimationState.ANIMATE


def test_supervisor_uses_bundle_duration_instead_of_marking_duration():
    supervisor = AnimationSupervisor(STANDING, animation_duration_s=2.65)
    start(supervisor)
    assert supervisor.step(3.44, None).state is AnimationState.ANIMATE
    out = supervisor.step(3.46, None)
    assert out.state is AnimationState.RETURN
    assert out.reset_walking_runtime


def test_cyclic_playback_wraps_without_resetting_actor_history_and_stops_after_bounded_cycles():
    supervisor = AnimationSupervisor(STANDING, animation_duration_s=1., cyclic=True, cycles=3)
    start(supervisor)
    first = supervisor.step(1.9, None)
    assert first.state is AnimationState.ANIMATE
    assert first.animation_elapsed_s == pytest.approx(1.1)
    assert not first.reset_animation_runtime
    assert supervisor.step(3.79, None).state is AnimationState.ANIMATE
    assert supervisor.step(3.81, None).state is AnimationState.RETURN


def test_cyclic_stop_finishes_current_cycle_before_return():
    supervisor = AnimationSupervisor(STANDING, animation_duration_s=1., cyclic=True, cycles=10)
    start(supervisor)
    assert supervisor.event('z', 1.2, supervisor.epoch)
    assert supervisor.step(1.79, None).state is AnimationState.ANIMATE
    assert supervisor.step(1.81, None).state is AnimationState.RETURN


@pytest.mark.parametrize('kwargs', [{'animation_duration_s': float('nan')}, {'animation_duration_s': -1}, {'cycles': 0}, {'cycles': 2}, {'cyclic': True, 'cycles': 1.5}])
def test_supervisor_rejects_invalid_or_untrained_repetition(kwargs):
    with pytest.raises(ValueError):
        AnimationSupervisor(STANDING, **kwargs)


def test_cyclic_stop_keeps_exit_hold_and_maps_to_final_reference_hold():
    supervisor = AnimationSupervisor(STANDING, animation_duration_s=1., cyclic=True,
                                     cycles=4, entry_hold_s=.5, exit_hold_s=.75)
    start(supervisor)
    assert supervisor.event('z', 1.6, supervisor.epoch)
    # Start .8 + entry .5 + one cycle 1.0 = 2.3, then exit hold .75.
    out = supervisor.step(2.4, None)
    assert out.state is AnimationState.ANIMATE
    assert out.animation_elapsed_s == pytest.approx(4.6)
    assert supervisor.step(3.06, None).state is AnimationState.RETURN


def test_repeated_stop_requests_cannot_extend_an_already_requested_stop():
    supervisor = AnimationSupervisor(STANDING, animation_duration_s=1., cyclic=True,
                                     cycles=4, exit_hold_s=.75)
    start(supervisor)
    assert supervisor.event('z', 1.2, supervisor.epoch)
    assert supervisor.event('z', 2., supervisor.epoch)
    assert supervisor.step(2.56, None).state is AnimationState.RETURN


def test_segmented_stop_plays_return_motion_before_final_hold():
    from robot_types.reference_policy import ReferencePlaybackCfg
    timing = ReferencePlaybackCfg(source_duration=1.9, loop_start_s=.6, loop_end_s=1.4,
                                  cycle_count=5)
    supervisor = AnimationSupervisor(STANDING, animation_duration_s=timing.cycle_duration_s,
        cyclic=True, cycles=5, entry_hold_s=timing.entry_hold_s+timing.intro_duration_s,
        exit_hold_s=timing.exit_hold_s+timing.outro_duration_s)
    start(supervisor)
    # Stop during the first tap. Skip remaining taps, not the authored return.
    assert supervisor.event('z', 2.1, supervisor.epoch)
    out = supervisor.step(2.9,None)  # playback elapsed 2.1, 0.2 into return
    assert out.state is AnimationState.ANIMATE
    sample = timing.sample(out.animation_elapsed_s)
    assert sample.active
    assert sample.source_time == pytest.approx(1.6)
    assert supervisor.step(3.96,None).state is AnimationState.RETURN


@pytest.mark.parametrize("name", ["marking", "tap"])
def test_default_catalog_loads_checked_in_named_bundle(name):
    from go2_description import repository_root
    from dog_training_deploy.go2.animation_runtime import AnimationBundle
    root = repository_root()
    catalog = root / "robots/go2/configs/actions.yaml"
    entries = yaml.safe_load(catalog.read_text())["actions"]
    assert set(entries) == {"marking", "tap"}
    path = resolve_action_bundle(name, catalog)
    assert path.is_relative_to(root / "policies/go2")
    bundle = AnimationBundle.load(path, device="cpu")
    assert bundle.action_name == name


def test_selected_tap_preserves_actor_reference_and_requested_count():
    import hashlib
    from go2_description import repository_root
    from dog_training_deploy.go2.animation_runtime import AnimationBundle
    root = resolve_action_bundle("tap", repository_root() / "robots/go2/configs/actions.yaml")
    assert hashlib.sha256((root / "model.ts").read_bytes()).hexdigest() == "e2aefc0121046575669bfca6a7a358f8f52142c25ea0221d386e9d9d56da8325"
    assert hashlib.sha256((root / "reference.npz").read_bytes()).hexdigest() == "4eb555ca160e1eb8f71d3cacce20c7ef10ea01b63fe8d6a41902bd3ab6a356b3"
    bundle = AnimationBundle.load(root, device="cpu")
    assert bundle.playback_mode == "cyclic"
    assert bundle.timing.cycle_count == 10
    assert bundle.duration_s == pytest.approx(10.35)
    for count in (1, 3, 10):
        bundle.set_cycles(count)
        assert bundle.timing.cycle_count == count
        assert bundle.duration_s == pytest.approx(2.35 + .8 * count)
