from pathlib import Path

import pytest
import yaml

from dog_training_deploy.go2.policy_config import load_policy_config, resolve_policy_config


@pytest.fixture
def payload():
    return {
        'model': 'model.ts',
        'observation_adapter': 'go2_locomotion_v1',
        'action_adapter': 'go2_joint_position_v1',
        'phase_period_s': .8,
        'command_limits': {'vx': [0, 1], 'vy': [0, 0], 'yaw': [0, 0],
                           'pitch': [0, 0], 'roll': [0, 0], 'height': [0, 0]},
    }


def write_config(tmp_path, payload):
    path = tmp_path / 'gait.yaml'
    path.write_text(yaml.safe_dump(payload))
    return path


def test_policy_config_resolves_model_and_named_command_order(tmp_path, payload):
    config = load_policy_config(write_config(tmp_path, payload))
    assert config.model == tmp_path / 'model.ts'
    assert config.observation_adapter == 'go2_locomotion_v1'
    assert config.action_adapter == 'go2_joint_position_v1'
    assert config.phase_period_s == .8
    assert config.command_limits == ((0., 1.), (0., 0.), (0., 0.), (0., 0.), (0., 0.), (0., 0.))


@pytest.mark.parametrize('field', ['observation_adapter', 'action_adapter'])
def test_policy_config_rejects_unknown_adapters(tmp_path, payload, field):
    payload[field] = 'arbitrary_python_path'
    with pytest.raises(ValueError, match=field):
        load_policy_config(write_config(tmp_path, payload))


@pytest.mark.parametrize('field', ['command_limits', 'phase_period_s'])
def test_gait_requires_explicit_capabilities(tmp_path, payload, field):
    del payload[field]
    with pytest.raises(ValueError, match=field):
        load_policy_config(write_config(tmp_path, payload))


@pytest.mark.parametrize('period', [0, -1, float('nan'), float('inf'), True, 'fast', None])
def test_invalid_phase_period_is_rejected(tmp_path, payload, period):
    payload['phase_period_s'] = period
    with pytest.raises(ValueError, match='phase_period_s'):
        load_policy_config(write_config(tmp_path, payload))


@pytest.mark.parametrize('limits', [None, [], {'vx': [0, 1]}])
def test_limits_require_all_six_named_axes(tmp_path, payload, limits):
    payload['command_limits'] = limits
    with pytest.raises(ValueError, match='command_limits'):
        load_policy_config(write_config(tmp_path, payload))


@pytest.mark.parametrize('pair', [[1, 0], [.5, 1], [-1, -.5], [0], [0, 1, 2],
                                 [0, float('inf')], [float('nan'), 1], [False, 1], ['0', 1], None])
def test_command_ranges_must_be_finite_ordered_and_allow_neutral(tmp_path, payload, pair):
    payload['command_limits']['vx'] = pair
    with pytest.raises(ValueError, match='command_limits'):
        load_policy_config(write_config(tmp_path, payload))


def test_unknown_capability_is_rejected(tmp_path, payload):
    payload['command_limits']['speed'] = [0, 1]
    with pytest.raises(ValueError, match='command_limits'):
        load_policy_config(write_config(tmp_path, payload))


def test_direct_checkpoint_retains_documented_generic_defaults():
    config = resolve_policy_config(gait=None, checkpoint='actor.ts')
    assert config.model == Path('actor.ts')
    assert config.phase_period_s == .6
    assert config.command_limits == ((-.75, 1.25), (-.4, .4), (-.75, .75),
                                     (-.3, .3), (-.2, .2), (-.06, .06))


def test_phase_observation_uses_selected_gait_period(tmp_path, payload, monkeypatch):
    from types import SimpleNamespace
    import torch
    from dog_training_deploy.go2 import locomotion_runtime
    from dog_training_deploy.go2.policy_registry import make_policy_adapters

    config = load_policy_config(write_config(tmp_path, payload))
    monkeypatch.setattr(locomotion_runtime.time, 'perf_counter', lambda: 0.)
    builder, _ = make_policy_adapters(config, default_joint_pos=torch.zeros(12),
                                     action_scale=torch.ones(12), device='cpu')
    state = SimpleNamespace(
        imu_state=SimpleNamespace(gyroscope=[0]*3, quaternion=[1,0,0,0]),
        motor_state=[SimpleNamespace(q=0., dq=0.) for _ in range(20)],
    )
    monkeypatch.setattr(locomotion_runtime.time, 'perf_counter', lambda: .2)
    moving = builder.build(state, torch.tensor([.5,0,0,0,0,0]))
    torch.testing.assert_close(moving[0, 12:14], torch.tensor([1., 0.]), atol=1e-6, rtol=0)
    stopped = builder.build(state, torch.zeros(6))
    assert stopped[0, 12:14].count_nonzero() == 0
