"""The evaluator measures a real rollout and writes a portable report."""
import importlib.util
import json

from go2_description import repository_root

spec = importlib.util.spec_from_file_location('evaluate_bound',
    repository_root() / 'evaluation/go2/evaluate_bound.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_evaluate_checkpoint_writes_clearance_contact_and_tracking_metrics(tmp_path):
    output = tmp_path / 'report.json'
    report = module.evaluate(
        repository_root()/'policies/go2/trot/model_12596.pt', output,
        envs_per_speed=1, steps=4, warmup_steps=0, device='cpu', seed=123,
    )
    assert json.loads(output.read_text()) == report
    assert report['envs_per_speed'] == 1
    assert report['hardware_validated'] is False
    assert set(report['speeds']) == {'0.5', '0.75', '1.0'}
    for row in report['speeds'].values():
        assert row['vx_error_mean'] >= 0
        assert 0 <= row['self_contact_step_fraction'] <= 1
        assert row['foot_shank_cost_mean'] >= 0
        assert row['termination_count'] >= 0



def test_stance_slip_matches_contact_names_instead_of_assuming_leg_order():
    from types import SimpleNamespace
    import torch

    # Sensor and site storage both use model order, not the evaluator's FR-first order.
    names = ['FL', 'FR', 'RL', 'RR']
    robot = SimpleNamespace(
        find_sites=lambda requested, preserve_order: (
            [names.index(name) for name in requested], requested),
        data=SimpleNamespace(site_lin_vel_w=torch.tensor([
            [[1., 0., 0.], [9., 0., 0.], [3., 0., 0.], [7., 0., 0.]],
            [[1., 0., 0.], [9., 0., 0.], [3., 0., 0.], [7., 0., 0.]],
        ])),
    )
    sensor = SimpleNamespace(
        primary_names=[f'robot/{name}_foot_collision' for name in names],
        data=SimpleNamespace(found=torch.tensor([[1., 0., 1., 0.], [0., 0., 0., 0.]])),
    )
    env = SimpleNamespace(scene={'robot': robot, 'feet_ground_contact': sensor})
    torch.testing.assert_close(module.stance_slip(env), torch.tensor([2., 0.]))


def test_evaluate_reports_fixed_actuator_delay_without_changing_default_task(tmp_path):
    from mjlab.tasks.registry import load_env_cfg
    report = module.evaluate(
        repository_root()/'policies/go2/trot/model_12596.pt', tmp_path/'delayed.json',
        envs_per_speed=1, steps=4, warmup_steps=0, device='cpu', seed=123,
        actuator_delay_steps=2,
    )
    assert report['actuator_delay_s'] == .01
    assert all(act.delay_max_lag == 0 for act in load_env_cfg(module.TASK).scene.entities[
        'robot'].articulation.actuators)


def test_evaluate_rejects_negative_actuator_delay(tmp_path):
    import pytest
    with pytest.raises(ValueError, match='actuator_delay_steps'):
        module.evaluate(tmp_path/'missing.pt', tmp_path/'report.json', actuator_delay_steps=-1)



def test_leg_diagnostics_distinguish_rear_reach_without_requiring_equal_swing():
    import torch
    # Body-frame foot positions relative to each hip, in FL FR RL RR order.
    position = torch.tensor([[[.1, 0., -.2], [.1, 0., -.2], [.3, 0., -.1], [.3, 0., -.1]]])
    velocity = torch.tensor([[[1., 0., 0.], [1., 0., 0.], [2., 0., 0.], [2., 0., 0.]]])
    force = torch.tensor([[[0., 0., 20.], [0., 0., 20.], [0., 0., 40.], [0., 0., 40.]]])
    torque = torch.tensor([[1.] * 6 + [2.] * 6])
    joint_velocity = torch.ones_like(torque)
    result = module.leg_diagnostics(position, velocity, force, torque, joint_velocity)
    torch.testing.assert_close(result['rear_forward_reach'], torch.tensor([.3]))
    torch.testing.assert_close(result['front_forward_reach'], torch.tensor([.1]))
    torch.testing.assert_close(result['rear_absolute_power'], torch.tensor([12.]))
    torch.testing.assert_close(result['front_absolute_power'], torch.tensor([6.]))
    torch.testing.assert_close(result['rear_vertical_force'], torch.tensor([80.]))


def test_speed_probe_uses_requested_commands_without_changing_training_envelope(tmp_path):
    from mjlab.tasks.registry import load_env_cfg
    report = module.evaluate(
        repository_root()/'policies/go2/trot/model_12596.pt', tmp_path/'speeds.json',
        envs_per_speed=1, steps=4, warmup_steps=0, device='cpu', seed=123,
        command_speeds=(.75, 1.25),
    )
    assert set(report['speeds']) == {'0.75', '1.25'}
    assert load_env_cfg(module.TASK).commands['twist'].ranges.lin_vel_x == (.5, 1.)


def test_speed_probe_rejects_empty_or_nonfinite_commands(tmp_path):
    import pytest
    for speeds in ((), (float('nan'),), (float('inf'),), (-1.,)):
        with pytest.raises(ValueError, match='command_speeds'):
            module.evaluate(tmp_path/'missing.pt', tmp_path/'out.json', command_speeds=speeds)
