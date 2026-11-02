from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TypedDict, cast

import torch
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply_inverse


def body_roll_rate_l2(env) -> torch.Tensor:
    """Discourage lateral rocking without suppressing the bound's pitch cycle."""
    return env.scene["robot"].data.root_link_ang_vel_b[:, 0].square()


def joint_power_l1(env) -> torch.Tensor:
    """Absolute joint mechanical power in watts, including positive and negative work."""
    data = env.scene["robot"].data
    return (data.qfrc_actuator * data.joint_vel).abs().sum(-1)


def hip_deviation_l2(env, asset_cfg: SceneEntityCfg, tolerance: float = .1) -> torch.Tensor:
    """Penalize hip drift outside a small allowance for balance corrections."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    data = env.scene[asset_cfg.name].data
    error = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
    excess = (error.abs() - tolerance).clamp_min(0.)
    return excess.square().sum(dim=-1)


def foot_shank_clearance_l2(
    env, asset_cfg: SceneEntityCfg, clearance: float = .04,
    foot_radius: float = .022, shank_radius: float = .035,
) -> torch.Tensor:
    """Cost of feet approaching other shanks, approximated by knee-to-foot capsules.

    Body and site selections must have matching leg order. The conservative shank
    radius covers the Go2 calf's offset collision shapes; this is shaping, not an
    exact mesh-distance or contact-force measurement.
    """
    if not math.isfinite(clearance) or clearance <= 0:
        raise ValueError("clearance must be finite and positive")
    data = env.scene[asset_cfg.name].data
    feet = data.site_pos_w[:, asset_cfg.site_ids]
    knees = data.body_link_pos_w[:, asset_cfg.body_ids]
    segments = feet - knees
    relative = feet[:, :, None] - knees[:, None, :]
    projection = (relative * segments[:, None]).sum(-1)
    projection = (projection / segments.square().sum(-1)[:, None].clamp_min(1e-8)).clamp(0., 1.)
    closest = knees[:, None] + projection[..., None] * segments[:, None]
    distance = (feet[:, :, None] - closest).norm(dim=-1) - foot_radius - shank_radius
    excess = ((clearance - distance) / clearance).clamp_min(0.)
    own_leg = torch.eye(feet.shape[1], device=feet.device, dtype=torch.bool)
    return excess.masked_fill(own_leg, 0.).square().sum(dim=(-1, -2))


def self_contact_cost(env, sensor_name: str, force_threshold: float = 1.) -> torch.Tensor:
    """Detect robot-to-robot force in the sensor's physics-step history."""
    history = env.scene[sensor_name].data.force_history
    assert history is not None
    return (history.norm(dim=-1) > force_threshold).any(dim=-1).any(dim=-1).float()


def front_rear_width_l2(
    env, asset_cfg: SceneEntityCfg, tolerance: float = .03, std: float = .05,
) -> torch.Tensor:
    """Discourage clearance obtained by widening only one pair (FR, FL, RR, RL)."""
    data = env.scene[asset_cfg.name].data
    offset = data.site_pos_w[:, asset_cfg.site_ids] - data.root_link_pos_w[:, None]
    local = quat_apply_inverse(data.root_link_quat_w[:, None].expand(-1, 4, -1), offset)
    front = local[:, 1, 1] - local[:, 0, 1]
    rear = local[:, 3, 1] - local[:, 2, 1]
    return (((front - rear).abs() - tolerance).clamp_min(0.) / std).square()


class VelocityPostureCommand(CommandTerm):
    cfg: "VelocityPostureCommandCfg"

    def __init__(self, cfg: "VelocityPostureCommandCfg", env):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        self.command_buffer = torch.zeros(self.num_envs, 6, device=self.device)
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["command_posture_mag"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.command_buffer

    def _update_metrics(self) -> None:
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max(max_command_time / self._env.step_dt, 1.0)
        self.metrics["error_vel_xy"] += (
            torch.norm(self.command_buffer[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2], dim=-1)
            / max_command_step
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.command_buffer[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
            / max_command_step
        )
        self.metrics["command_posture_mag"] += (
            torch.norm(self.command_buffer[:, 3:], dim=-1) / max_command_step
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        self.command_buffer[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        self.command_buffer[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        self.command_buffer[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
        self.command_buffer[env_ids, 3] = r.uniform_(*self.cfg.ranges.body_pitch)
        self.command_buffer[env_ids, 4] = r.uniform_(*self.cfg.ranges.body_roll)
        self.command_buffer[env_ids, 5] = r.uniform_(*self.cfg.ranges.base_height_offset)
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        """Zero velocity commands for standing environments in the updated scope."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        assert env_ids is not None
        standing_env_ids = env_ids[self.is_standing_env[env_ids]]
        if len(standing_env_ids) > 0:
            self.command_buffer[standing_env_ids, :3] = 0.0


class VelocityPostureCommandStage(TypedDict, total=False):
    step: int
    lin_vel_x: tuple[float, float]
    lin_vel_y: tuple[float, float]
    ang_vel_z: tuple[float, float]
    body_pitch: tuple[float, float]
    body_roll: tuple[float, float]
    base_height_offset: tuple[float, float]
    rel_standing_envs: float


@dataclass(kw_only=True)
class VelocityPostureCommandCfg(CommandTermCfg):
    entity_name: str
    rel_standing_envs: float = 0.1

    @dataclass
    class Ranges:
        lin_vel_x: tuple[float, float]
        lin_vel_y: tuple[float, float]
        ang_vel_z: tuple[float, float]
        body_pitch: tuple[float, float]
        body_roll: tuple[float, float]
        base_height_offset: tuple[float, float]

    ranges: Ranges

    @dataclass
    class VizCfg:
        z_offset: float = 0.2
        scale: float = 0.5

    viz: VizCfg = field(default_factory=VizCfg)

    def build(self, env) -> VelocityPostureCommand:
        return VelocityPostureCommand(self, env)


@dataclass(kw_only=True)
class SignedVelocityYawGridCommandCfg(VelocityPostureCommandCfg):
    """Competence-gated signed forward-speed by yaw-rate command grid."""

    vx_centers: tuple[float, ...] = (-0.75, -0.38, 0.0, 0.38, 0.75, 1.25, 1.75)
    yaw_centers: tuple[float, ...] = (-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75)
    initial_vx_abs: float = 0.38
    initial_yaw_abs: float = 0.25
    promotion_episodes: int = 200
    survival_threshold: float = 0.98
    tracking_threshold: float = 0.75
    new_cell_max_mass: float = 0.10

    def build(self, env) -> "SignedVelocityYawGridCommand":
        return SignedVelocityYawGridCommand(self, env)


class SignedVelocityYawGridCommand(VelocityPostureCommand):
    """Sample held commands from a competence-gated signed ``vx × yaw`` grid."""

    cfg: SignedVelocityYawGridCommandCfg

    def __init__(self, cfg: SignedVelocityYawGridCommandCfg, env):
        super().__init__(cfg, env)
        self.vx_centers = torch.tensor(cfg.vx_centers, device=self.device)
        self.yaw_centers = torch.tensor(cfg.yaw_centers, device=self.device)
        if self.vx_centers.numel() != 7 or self.yaw_centers.numel() != 7:
            raise ValueError("Signed velocity-yaw curriculum requires a 7x7 grid")
        vx, yaw = torch.meshgrid(self.vx_centers, self.yaw_centers, indexing="ij")
        self.unlocked_cells = (vx.abs() <= cfg.initial_vx_abs) & (yaw.abs() <= cfg.initial_yaw_abs)
        self.promoted_cells = torch.zeros((7, 7), dtype=torch.bool, device=self.device)
        self.completed_episodes = torch.zeros((7, 7), dtype=torch.long, device=self.device)
        self.survived_episodes = torch.zeros((7, 7), dtype=torch.long, device=self.device)
        self.tracking_sum = torch.zeros((7, 7), device=self.device)
        self.active_cell_indices = torch.zeros((self.num_envs, 2), dtype=torch.long, device=self.device)
        self.episode_tracking_sum = torch.zeros(self.num_envs, device=self.device)
        self.episode_tracking_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.metrics.update(
            grid_unlocked_cells=torch.zeros(self.num_envs, device=self.device),
            grid_completed_episodes=torch.zeros(self.num_envs, device=self.device),
            grid_survival_rate=torch.zeros(self.num_envs, device=self.device),
            grid_tracking_mean=torch.zeros(self.num_envs, device=self.device),
            grid_sampling_entropy=torch.zeros(self.num_envs, device=self.device),
            grid_new_cell_mass=torch.zeros(self.num_envs, device=self.device),
        )
        self._refresh_curriculum_metrics()

    def cell_index(self, vx: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """Return nearest signed grid indices for paired forward and yaw commands."""
        vx_index = (vx.unsqueeze(-1) - self.vx_centers).abs().argmin(dim=-1)
        yaw_index = (yaw.unsqueeze(-1) - self.yaw_centers).abs().argmin(dim=-1)
        return torch.stack((vx_index, yaw_index), dim=-1)

    def sampling_probabilities(self) -> torch.Tensor:
        """Inverse-completed-episode probabilities over currently unlocked cells."""
        weights = torch.where(
            self.unlocked_cells,
            1.0 / (self.completed_episodes.to(torch.float) + 1.0),
            torch.zeros_like(self.tracking_sum),
        )
        probabilities = weights / weights.sum()
        promoted_mass = probabilities[self.promoted_cells].sum()
        if promoted_mass > self.cfg.new_cell_max_mass:
            probabilities[self.promoted_cells] *= self.cfg.new_cell_max_mass / promoted_mass
            probabilities[~self.promoted_cells] *= (1.0 - self.cfg.new_cell_max_mass) / (
                1.0 - promoted_mass
            )
        return probabilities

    def _promote_adjacent_cells(self) -> None:
        previously_unlocked = self.unlocked_cells.clone()
        completed = self.completed_episodes >= self.cfg.promotion_episodes
        survival = self.survived_episodes.to(torch.float) / self.completed_episodes.clamp_min(1)
        tracking = self.tracking_sum / self.completed_episodes.clamp_min(1)
        qualified = self.unlocked_cells & completed & (survival >= self.cfg.survival_threshold) & (
            tracking >= self.cfg.tracking_threshold
        )
        for vx_index, yaw_index in qualified.nonzero(as_tuple=False).tolist():
            for next_vx, next_yaw in ((vx_index - 1, yaw_index), (vx_index + 1, yaw_index), (vx_index, yaw_index - 1), (vx_index, yaw_index + 1)):
                if 0 <= next_vx < 7 and 0 <= next_yaw < 7:
                    self.unlocked_cells[next_vx, next_yaw] = True
        self.promoted_cells |= self.unlocked_cells & ~previously_unlocked

    def _refresh_curriculum_metrics(self) -> None:
        probabilities = self.sampling_probabilities()
        visited = self.completed_episodes > 0
        survival = self.survived_episodes[visited].sum().to(torch.float) / self.completed_episodes[visited].sum().clamp_min(1)
        tracking = self.tracking_sum[visited].sum() / self.completed_episodes[visited].sum().clamp_min(1)
        entropy = -(probabilities[probabilities > 0] * probabilities[probabilities > 0].log()).sum()
        entropy = entropy / torch.log(torch.tensor(float(probabilities.numel()), device=self.device))
        self.metrics["grid_unlocked_cells"].fill_(self.unlocked_cells.sum())
        self.metrics["grid_completed_episodes"].fill_(self.completed_episodes.sum())
        self.metrics["grid_survival_rate"].fill_(survival)
        self.metrics["grid_tracking_mean"].fill_(tracking)
        self.metrics["grid_sampling_entropy"].fill_(entropy)
        self.metrics["grid_new_cell_mass"].fill_(probabilities[self.promoted_cells].sum())

    def _record_completed_episodes(self, env_ids: torch.Tensor) -> None:
        completed = env_ids[self.episode_tracking_steps[env_ids] > 0]
        if len(completed) == 0:
            return
        cells = self.active_cell_indices[completed]
        flat_cells = cells[:, 0] * 7 + cells[:, 1]
        self.completed_episodes += torch.bincount(flat_cells, minlength=49).reshape(7, 7)
        survived = ~self._env.termination_manager.terminated[completed]
        if torch.any(survived):
            survived_cells = flat_cells[survived]
            self.survived_episodes += torch.bincount(survived_cells, minlength=49).reshape(7, 7)
        tracking = self.episode_tracking_sum[completed] / self.episode_tracking_steps[completed]
        self.tracking_sum.view(-1).scatter_add_(0, flat_cells, tracking)
        self._promote_adjacent_cells()

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        assert isinstance(env_ids, torch.Tensor)
        self._record_completed_episodes(env_ids)
        self._refresh_curriculum_metrics()
        self.episode_tracking_sum[env_ids] = 0.0
        self.episode_tracking_steps[env_ids] = 0
        return super().reset(env_ids)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        probabilities = self.sampling_probabilities().flatten()
        sampled = torch.multinomial(probabilities, len(env_ids), replacement=True)
        self.active_cell_indices[env_ids, 0] = torch.div(sampled, 7, rounding_mode="floor")
        self.active_cell_indices[env_ids, 1] = sampled.remainder(7)
        cells = self.active_cell_indices[env_ids]
        vx = self.vx_centers[cells[:, 0]]
        yaw = self.yaw_centers[cells[:, 1]]
        # Jitter inside a half-cell so the grid owns coverage without producing
        # exactly 49 command tuples. Clamp initially safe edge cells to the
        # documented low/mid envelope; later unlocked cells retain their natural
        # midpoint bounds within the trot V3 command envelope.
        vx_half_width = torch.where(cells[:, 0].eq(0) | cells[:, 0].eq(6), 0.19, 0.19)
        yaw_half_width = torch.where(cells[:, 1].eq(0) | cells[:, 1].eq(6), 0.125, 0.125)
        jittered_vx = vx + torch.empty(len(env_ids), device=self.device).uniform_(-1.0, 1.0) * vx_half_width
        jittered_yaw = yaw + torch.empty(len(env_ids), device=self.device).uniform_(-1.0, 1.0) * yaw_half_width
        initial_vx = vx.abs() <= self.cfg.initial_vx_abs
        initial_yaw = yaw.abs() <= self.cfg.initial_yaw_abs
        jittered_vx = torch.where(initial_vx, jittered_vx.clamp(-self.cfg.initial_vx_abs, self.cfg.initial_vx_abs), jittered_vx)
        jittered_yaw = torch.where(initial_yaw, jittered_yaw.clamp(-self.cfg.initial_yaw_abs, self.cfg.initial_yaw_abs), jittered_yaw)
        self.command_buffer[env_ids, 0] = jittered_vx.clamp(*self.cfg.ranges.lin_vel_x)
        self.command_buffer[env_ids, 1] = torch.empty(len(env_ids), device=self.device).uniform_(
            *self.cfg.ranges.lin_vel_y
        )
        self.command_buffer[env_ids, 2] = jittered_yaw.clamp(*self.cfg.ranges.ang_vel_z)
        self.command_buffer[env_ids, 3] = torch.empty(len(env_ids), device=self.device).uniform_(
            *self.cfg.ranges.body_pitch
        )
        self.command_buffer[env_ids, 4] = torch.empty(len(env_ids), device=self.device).uniform_(
            *self.cfg.ranges.body_roll
        )
        self.command_buffer[env_ids, 5] = torch.empty(len(env_ids), device=self.device).uniform_(
            *self.cfg.ranges.base_height_offset
        )
        self.is_standing_env[env_ids] = False

    def _update_metrics(self) -> None:
        super()._update_metrics()
        linear_error = torch.sum(
            torch.square(self.command_buffer[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2]), dim=-1
        )
        yaw_error = torch.square(self.command_buffer[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
        tracking_product = torch.exp(-linear_error / 0.25) * torch.exp(-yaw_error / 0.5)
        self.episode_tracking_sum += tracking_product
        self.episode_tracking_steps += 1


def velocity_posture_commands(
    env,
    env_ids: torch.Tensor,
    command_name: str,
    stages: list[VelocityPostureCommandStage],
    start_step: int = 0,
) -> dict[str, torch.Tensor]:
    del env_ids
    if start_step < 0:
        raise ValueError("start_step must be non-negative")
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None
    cfg = cast(VelocityPostureCommandCfg, command_term.cfg)
    curriculum_step = max(env.common_step_counter - start_step, 0)

    for stage in stages:
        if curriculum_step >= stage["step"]:
            if "lin_vel_x" in stage:
                cfg.ranges.lin_vel_x = stage["lin_vel_x"]
            if "lin_vel_y" in stage:
                cfg.ranges.lin_vel_y = stage["lin_vel_y"]
            if "ang_vel_z" in stage:
                cfg.ranges.ang_vel_z = stage["ang_vel_z"]
            if "body_pitch" in stage:
                cfg.ranges.body_pitch = stage["body_pitch"]
            if "body_roll" in stage:
                cfg.ranges.body_roll = stage["body_roll"]
            if "base_height_offset" in stage:
                cfg.ranges.base_height_offset = stage["base_height_offset"]
            if "rel_standing_envs" in stage:
                cfg.rel_standing_envs = stage["rel_standing_envs"]

    return {
        "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
        "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
        "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0]),
        "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1]),
        "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0]),
        "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
        "body_pitch_min": torch.tensor(cfg.ranges.body_pitch[0]),
        "body_pitch_max": torch.tensor(cfg.ranges.body_pitch[1]),
        "body_roll_min": torch.tensor(cfg.ranges.body_roll[0]),
        "body_roll_max": torch.tensor(cfg.ranges.body_roll[1]),
        "base_height_offset_min": torch.tensor(cfg.ranges.base_height_offset[0]),
        "base_height_offset_max": torch.tensor(cfg.ranges.base_height_offset[1]),
        "rel_standing_envs": torch.tensor(cfg.rel_standing_envs),
    }


def phase_from_velocity_command(
    env, period: float, command_name: str, velocity_dims: int = 3
) -> torch.Tensor:
    global_phase = (env.episode_length_buf * env.step_dt) % period / period
    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    command = env.command_manager.get_command(command_name)
    stand_mask = torch.linalg.norm(command[:, :velocity_dims], dim=1) < 0.1
    return torch.where(stand_mask.unsqueeze(1), torch.zeros_like(phase), phase)


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def track_body_posture(
    env,
    command_name: str,
    nominal_base_height: float,
    pitch_scale: float = 1.0,
    roll_scale: float = 1.0,
    height_scale: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    quat = asset.data.root_link_quat_w
    roll, pitch, _ = euler_xyz_from_quat(quat)
    base_height = asset.data.root_link_pos_w[:, 2]

    target_pitch = command[:, 3]
    target_roll = command[:, 4]
    target_height = nominal_base_height + command[:, 5]

    pitch_err = pitch - target_pitch
    roll_err = roll - target_roll
    height_err = base_height - target_height

    posture_error = (
        pitch_scale * torch.square(pitch_err)
        + roll_scale * torch.square(roll_err)
        + height_scale * torch.square(height_err)
    )
    env.extras["log"]["Metrics/posture_pitch_abs"] = torch.mean(torch.abs(pitch_err))
    env.extras["log"]["Metrics/posture_roll_abs"] = torch.mean(torch.abs(roll_err))
    env.extras["log"]["Metrics/posture_height_abs"] = torch.mean(torch.abs(height_err))
    return torch.exp(-posture_error)
