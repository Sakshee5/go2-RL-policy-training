#!/usr/bin/env python3
"""Compare bound checkpoints at fixed forward speeds; no hardware commands."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

import mujoco
import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply_inverse
from go2_rl_skills_v1.tasks.go2.locomotion_terms import foot_shank_clearance_l2, self_contact_cost

TASK = 'Go2RLSkills-Go2-Locomotion-Bound-v1'
SPEEDS = (.5, .75, 1.)


def leg_diagnostics(position, velocity, force, torque, joint_velocity):
    """Pair-level diagnostics in explicit FL, FR, RL, RR order; no symmetry target."""
    result = {}
    for pair, feet, joints in [('front', slice(0, 2), slice(0, 6)),
                               ('rear', slice(2, 4), slice(6, 12))]:
        result[pair + '_forward_reach'] = position[:, feet, 0].clamp_min(0.).amax(-1)
        result[pair + '_foot_speed'] = velocity[:, feet].norm(dim=-1).mean(-1)
        result[pair + '_vertical_force'] = force[:, feet, 2].abs().sum(-1)
        result[pair + '_absolute_power'] = (torque[:, joints] * joint_velocity[:, joints]).abs().sum(-1)
    return result


def stance_slip(env) -> torch.Tensor:
    """Pair contact flags with the corresponding foot, using resolved sensor order."""
    robot = env.scene['robot']
    sensor = env.scene['feet_ground_contact']
    names = [name.rsplit('/', 1)[-1].removesuffix('_foot_collision')
             for name in sensor.primary_names]
    sites, _ = robot.find_sites(names, preserve_order=True)
    speed = robot.data.site_lin_vel_w[:, sites, :2].norm(dim=-1)
    contacts = (sensor.data.found > 0).float()
    return (speed * contacts).sum(-1) / contacts.sum(-1).clamp_min(1.)


def evaluate(checkpoint: Path, output: Path, *, envs_per_speed: int = 16,
             steps: int = 600, warmup_steps: int = 100, seed: int = 2026,
             device: str | None = None, geometry_audit: bool = False,
             actuator_delay_steps: int = 0, command_speeds: tuple[float, ...] = SPEEDS) -> dict:
    if envs_per_speed < 1 or not 0 <= warmup_steps < steps:
        raise ValueError('Require positive envs_per_speed and 0 <= warmup_steps < steps')
    if actuator_delay_steps < 0:
        raise ValueError('actuator_delay_steps must be nonnegative')
    if not command_speeds or any(not math.isfinite(s) or s <= 0 for s in command_speeds):
        raise ValueError('command_speeds must contain positive finite speeds')
    device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    cfg = load_env_cfg(TASK, play=True)
    articulation = cfg.scene.entities['robot'].articulation
    articulation.actuators = tuple(replace(
        act, delay_min_lag=actuator_delay_steps, delay_max_lag=actuator_delay_steps,
    ) for act in articulation.actuators)
    cfg.seed = seed
    cfg.scene.num_envs = len(command_speeds) * envs_per_speed
    cfg.commands['twist'].resampling_time_range = (1000., 1000.)
    cfg.commands['twist'].rel_standing_envs = 0.
    agent = load_rl_cfg(TASK)
    raw = ManagerBasedRlEnv(cfg, device=device)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    try:
        runner = load_runner_cls(TASK)(env, asdict(agent), device=device)
        runner.load(str(checkpoint), load_cfg={'actor': True}, strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)
        raw.reset()
        robot = raw.scene['robot']
        feet_order = raw.scene['feet_ground_contact'].primary_names
        leg_names = ['FL', 'FR', 'RL', 'RR']
        diagnostic_sites, _ = robot.find_sites(leg_names, preserve_order=True)
        hip_bodies, _ = robot.find_bodies([leg + '_hip' for leg in leg_names], preserve_order=True)
        diagnostic_joints, _ = robot.find_joints(
            [leg + '_' + joint + '_joint' for leg in leg_names for joint in ('hip', 'thigh', 'calf')],
            preserve_order=True)
        force_indices = [next(i for i, name in enumerate(feet_order)
                              if name.rsplit('/', 1)[-1] == leg + '_foot_collision') for leg in leg_names]
        sites, _ = robot.find_sites(['FR', 'FL', 'RR', 'RL'], preserve_order=True)
        limb_cfg = cfg.rewards['foot_shank_clearance'].params['asset_cfg']
        limb_cfg.resolve(raw.scene)
        command = raw.command_manager.get_term('twist')
        speeds = torch.tensor(command_speeds, device=device).repeat_interleave(envs_per_speed)
        failures = torch.zeros(cfg.scene.num_envs, device=device)
        samples = {}
        foot_positions = []
        audit = None
        if geometry_audit:
            model = Entity(cfg.scene.entities['robot']).compile()
            native = mujoco.MjData(model)
            addresses = [model.joint(n).qposadr[0] for n in robot.joint_names]
            leg_geoms = [i for i in range(model.ngeom) if model.geom_contype[i] > 0
                         and model.geom(i).name[:2] in ('FR', 'FL', 'RR', 'RL')]
            pairs = [(a, b) for a in leg_geoms for b in leg_geoms if a < b
                     and model.geom(a).name[:2] != model.geom(b).name[:2]]
            audit = {'sampled_states': 0, 'minimum_distance_m': .1, 'closest_pair': None,
                     'scope': 'One robot per speed at control steps; simplified collision geometry, not mesh clearance.'}
        with torch.inference_mode():
            for step in range(steps):
                command.command_buffer.zero_()
                command.command_buffer[:, 0] = speeds
                command.is_standing_env[:] = False
                _, _, terminated, _, _ = raw.step(policy(env.get_observations()))
                failures += terminated
                if step < warmup_steps:
                    continue
                data = robot.data
                feet = raw.scene['feet_ground_contact'].data
                offset = data.site_pos_w[:, sites] - data.root_link_pos_w[:, None]
                local = quat_apply_inverse(data.root_link_quat_w[:, None].expand(-1, 4, -1), offset)
                front, rear = local[:, 1, 1] - local[:, 0, 1], local[:, 3, 1] - local[:, 2, 1]
                gait = cfg.rewards['foot_gait']
                row = {
                    'vx_error': (data.root_link_lin_vel_b[:, 0] - speeds).abs(),
                    'vy_abs': data.root_link_lin_vel_b[:, 1].abs(),
                    'roll_rate_abs': data.root_link_ang_vel_b[:, 0].abs(),
                    'pitch_rate_abs': data.root_link_ang_vel_b[:, 1].abs(),
                    'width_difference': (front - rear).abs(),
                    'foot_shank_cost': foot_shank_clearance_l2(raw, limb_cfg),
                    'self_contact': self_contact_cost(raw, 'self_contact'),
                    'stance_slip': stance_slip(raw),
                    'foot_force_peak': feet.force.norm(dim=-1).amax(-1),
                    'gait': gait.func(raw, **gait.params),
                }
                hip_offset = data.site_pos_w[:, diagnostic_sites] - data.body_link_pos_w[:, hip_bodies]
                hip_local = quat_apply_inverse(data.root_link_quat_w[:, None].expand(-1, 4, -1), hip_offset)
                foot_positions.append(hip_local[:, :, 0].clone())
                row.update(leg_diagnostics(
                    hip_local, data.site_lin_vel_w[:, diagnostic_sites], feet.force[:, force_indices],
                    data.qfrc_actuator[:, diagnostic_joints], data.joint_vel[:, diagnostic_joints]))
                for name, value in row.items():
                    samples.setdefault(name, []).append(value.clone())
                if audit is not None:
                    for q in data.joint_pos[::envs_per_speed].cpu().numpy():
                        native.qpos[:] = model.qpos0
                        native.qpos[addresses] = q
                        mujoco.mj_forward(model, native)
                        audit['sampled_states'] += 1
                        for a, b in pairs:
                            distance = mujoco.mj_geomDistance(model, native, a, b, .1, None)
                            if distance < audit['minimum_distance_m']:
                                audit['minimum_distance_m'] = float(distance)
                                audit['closest_pair'] = [model.geom(a).name, model.geom(b).name]
        report = {'checkpoint': str(checkpoint.resolve()), 'seed': seed, 'device': device,
                  'envs_per_speed': envs_per_speed, 'duration_s': steps * raw.step_dt,
                  'warmup_s': warmup_steps * raw.step_dt, 'hardware_validated': False,
                  'actuator_delay_s': actuator_delay_steps * cfg.sim.mujoco.timestep,
                  'contact_order': feet_order,
                  'notes': ['Width includes swing and stance.',
                            'Self-contact uses four physics samples per control step; resets clear sensor history.',
                            'Foot force is peak per control step, not a landing-only or substep impact statistic.'],
                  'speeds': {}, 'geometry_audit': audit}
        for index, speed in enumerate(command_speeds):
            part = slice(index * envs_per_speed, (index + 1) * envs_per_speed)
            row = {}
            for name, values in samples.items():
                batch = torch.stack(values)[:, part]
                row[name + '_mean'] = float(batch.mean())
                row[name + '_p95'] = float(torch.quantile(batch.flatten(), .95))
            row['self_contact_step_fraction'] = row.pop('self_contact_mean')
            row['termination_count'] = int(failures[part].sum())
            trajectories = torch.stack(foot_positions)[:, part]
            excursions = trajectories.amax(0) - trajectories.amin(0)
            row['front_foot_x_excursion_mean'] = float(excursions[:, :2].mean())
            row['rear_foot_x_excursion_mean'] = float(excursions[:, 2:].mean())
            report['speeds'][str(speed)] = row
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
        return report
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--envs-per-speed', type=int, default=16)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device')
    parser.add_argument('--speeds', dest='command_speeds', type=float, nargs='+', default=SPEEDS,
                        help='Forward command speeds for evaluation; does not expand training support.')
    parser.add_argument('--geometry-audit', action='store_true')
    parser.add_argument('--actuator-delay-steps', type=int, default=0,
                        help='Fixed command delay in physics steps; sensitivity test, not measured hardware latency.')
    report = evaluate(**vars(parser.parse_args()))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
