"""Device-resident reference targets and correction action state."""

from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from .abi import ACTION_SCALE, JOINT_LOWER, JOINT_UPPER
from .task import ReferenceEpisode, POLICY_DT
from robot_types.reference_policy import ReferencePlaybackCfg


class ReferenceCorrectionAction(ActionTerm):
    cfg: "ReferenceCorrectionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.entity_name]
        # Load and name-map once at construction, then index a device resident
        # policy-rate table.  No NPZ I/O or host copies occur in rollout terms.
        episode = ReferenceEpisode.load(cfg.reference_path, cfg.timing)
        if not math.isclose(
            episode.reference.duration, cfg.timing.source_duration, abs_tol=1e-8
        ):
            raise ValueError("reference duration does not match the action timing")
        if cfg.action_scale not in (0.25, 0.35, 0.4):
            raise ValueError("unsupported reference correction scale")
        self.timing = cfg.timing
        self._cycle_steps = round(cfg.timing.cycle_duration_s / POLICY_DT)
        self._loop_start_step = round(
            (cfg.timing.entry_hold_s + cfg.timing.intro_duration_s) / POLICY_DT
        )
        self._max_episode_steps = math.ceil(
            cfg.timing.episode_duration_s / POLICY_DT - 1e-9
        )
        if cfg.cycle_count_range is not None:
            low, high = cfg.cycle_count_range
            if (
                type(low) is not int
                or type(high) is not int
                or not 1 <= low <= high <= cfg.timing.cycle_count
                or not math.isclose(
                    self._cycle_steps * POLICY_DT,
                    cfg.timing.cycle_duration_s,
                    abs_tol=1e-8,
                )
            ):
                raise ValueError(
                    "random cycle range must fit the maximum schedule and policy-rate cycle grid"
                )
        self.cycle_counts = torch.full(
            (env.num_envs,), cfg.timing.cycle_count, dtype=torch.long, device=env.device
        )
        ticks = np.arange(
            0.0, episode.cfg.episode_duration_s + POLICY_DT / 2, POLICY_DT
        )
        table = np.empty((len(ticks), 12), np.float32)
        grounded = np.zeros((len(ticks), 4), bool)
        heights = np.zeros((len(ticks), 4), np.float32)
        quats = np.tile(np.array((1.0, 0.0, 0.0, 0.0), np.float32), (len(ticks), 1))
        positions = np.zeros((len(ticks), 2), np.float32)
        first_xy = episode.reference.sample(0.0)["base_positions"][:2]
        for i, elapsed in enumerate(ticks):
            sample = episode.sample(float(elapsed))
            table[i] = sample["reference"]["joint_positions"]
            if "grounded" in sample["reference"]:
                grounded[i] = sample["reference"]["grounded"]
                heights[i] = sample["reference"].get("foot_height_errors", 0.0)
                quats[i] = sample["reference"].get("base_quaternions_wxyz", quats[i])
                positions[i] = sample["reference"]["base_positions"][:2] - first_xy
            else:
                # Standing entry/exit intends all four supports.
                grounded[i] = True
        robot_names = tuple(self.robot.joint_names)
        try:
            order = np.asarray(
                [robot_names.index(name) for name in episode.reference.joint_names]
            )
        except ValueError as error:
            raise ValueError(
                "Go2 model lacks a required reference joint name"
            ) from error
        self.joint_ids = torch.as_tensor(order, dtype=torch.long, device=env.device)
        foot_ids, foot_names = self.robot.find_sites(
            ("FL", "FR", "RL", "RR"), preserve_order=True
        )
        if tuple(foot_names) != ("FL", "FR", "RL", "RR"):
            raise ValueError("Go2 model lacks canonical reference foot sites")
        self.foot_site_ids = torch.as_tensor(
            foot_ids, dtype=torch.long, device=env.device
        )
        # The cache stays in frozen canonical ABI order.  Joint IDs are used at
        # the simulator boundary, so model/actuator ordering can never leak into
        # the actor ABI.
        self._phase_table = torch.as_tensor(
            [episode.sample(float(t))["phase"] for t in ticks],
            dtype=torch.float32,
            device=env.device,
        )
        self._reference_table = torch.as_tensor(
            table, dtype=torch.float32, device=env.device
        )
        self._grounded_table = torch.as_tensor(
            grounded, dtype=torch.bool, device=env.device
        )
        self._height_table = torch.as_tensor(
            heights, dtype=torch.float32, device=env.device
        )
        self._quat_table = torch.as_tensor(
            quats, dtype=torch.float32, device=env.device
        )
        self._position_table = torch.as_tensor(
            positions, dtype=torch.float32, device=env.device
        )
        self._anchor_yaw_quat = torch.tensor(
            (1.0, 0.0, 0.0, 0.0), device=env.device
        ).repeat(env.num_envs, 1)
        self.anchor_xy = torch.zeros(env.num_envs, 2, device=env.device)
        self.stance_feet_xy = torch.zeros(env.num_envs, 4, 2, device=env.device)
        self.foot_anchor_pending = torch.ones(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self._raw = torch.zeros(env.num_envs, 12, device=env.device)
        self.previous_action = torch.zeros_like(self._raw)

    @property
    def action_dim(self):
        return 12

    @property
    def raw_action(self):
        return self._raw

    def stance_foot_anchor_xy(self):
        # Reset qpos is not yet reflected in derived site positions at reset().
        # The first reward call follows physics/kinematics refresh; capture once
        # per physical episode, retaining the anchor across all reference cycles.
        current = self.robot.data.site_pos_w[:, self.foot_site_ids, :2]
        pending = self.foot_anchor_pending
        self.stance_feet_xy[pending] = current[pending]
        self.foot_anchor_pending[:] = False
        return self.stance_feet_xy

    def _table_index(self):
        index = self._env.episode_length_buf
        # Each environment skips only the unrequested loop copies. The same
        # cached intro and complete outro are retained, including final holds.
        loop_end = self._loop_start_step + self.cycle_counts * self._cycle_steps
        skip = (self.timing.cycle_count - self.cycle_counts) * self._cycle_steps
        return torch.clamp(
            index + torch.where(index >= loop_end, skip, 0),
            0,
            self._reference_table.shape[0] - 1,
        )

    def episode_steps(self):
        return (
            self._max_episode_steps
            - (self.timing.cycle_count - self.cycle_counts) * self._cycle_steps
        )

    def time_out(self):
        return self._env.episode_length_buf >= self.episode_steps()

    def phase(self):
        return self._phase_table[self._table_index()]

    def reference_q(self):
        return self._reference_table[self._table_index()]

    def grounded(self):
        return self._grounded_table[self._table_index()]

    def foot_heights(self):
        return self._height_table[self._table_index()]

    def reference_xy(self):
        offset = self._position_table[self._table_index()]
        w, _, _, z = self._anchor_yaw_quat.unbind(-1)
        c, s = w.square() - z.square(), 2 * w * z
        x, y = offset.unbind(-1)
        return self.anchor_xy + torch.stack((c * x - s * y, s * x + c * y), -1)

    def reference_quat(self):
        q = self._quat_table[self._table_index()]
        a = self._anchor_yaw_quat
        aw, ax, ay, az = a.unbind(-1)
        w, x, y, z = q.unbind(-1)
        return torch.stack(
            (
                aw * w - ax * x - ay * y - az * z,
                aw * x + ax * w + ay * z - az * y,
                aw * y - ax * z + ay * w + az * x,
                aw * z + ax * y - ay * x + az * w,
            ),
            -1,
        )

    def process_actions(self, actions):
        self.previous_action.copy_(torch.clamp(actions, -1.0, 1.0))
        self._raw.copy_(self.previous_action)

    def apply_actions(self):
        target = torch.clamp(
            self.reference_q() + self.cfg.action_scale * self._raw,
            torch.as_tensor(JOINT_LOWER, device=self.device),
            torch.as_tensor(JOINT_UPPER, device=self.device),
        )
        self.robot.set_joint_position_target(target, joint_ids=self.joint_ids)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0.0
        self.previous_action[ids] = 0.0
        self.foot_anchor_pending[ids] = True
        if self.cfg.cycle_count_range is not None:
            low, high = self.cfg.cycle_count_range
            self.cycle_counts[ids] = torch.randint(
                low, high + 1, self.cycle_counts[ids].shape, device=self.device
            )
        # Reset events write qpos before derived xquat/xpos are refreshed.
        raw = self.robot.data.data.qpos[ids]
        adr = self.robot.data.indexing.free_joint_q_adr
        q = raw[:, adr[3:7]]
        w, x, y, z = q.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self._anchor_yaw_quat[ids] = torch.stack(
            (
                torch.cos(yaw / 2),
                torch.zeros_like(yaw),
                torch.zeros_like(yaw),
                torch.sin(yaw / 2),
            ),
            -1,
        )
        self.anchor_xy[ids] = raw[:, adr[:2]]
        return {}


@dataclass(kw_only=True)
class ReferenceCorrectionActionCfg(ActionTermCfg):
    reference_path: str
    timing: ReferencePlaybackCfg
    entity_name: str = "robot"
    cycle_count_range: tuple[int, int] | None = None
    action_scale: float = ACTION_SCALE

    def build(self, env):
        return ReferenceCorrectionAction(self, env)


def reference_time_out(env):
    return env.action_manager.get_term("correction").time_out()
