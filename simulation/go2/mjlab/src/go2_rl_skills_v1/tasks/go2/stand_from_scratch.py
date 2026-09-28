from __future__ import annotations

"""Teaching-oriented fully local Go2 standing task.

This module is the first "from scratch" manager-based MJLab example in the
project repo. It is intentionally smaller than the locomotion tasks so a new
reader can see the full task structure without also unpacking terrain scans,
velocity curriculum, and gait-specific rewards.

Important boundary:
- the Go2 robot asset content is vendored locally in this repo with upstream provenance
- the task definition below is project-owned and written locally in this repo

That split is deliberate. The educational goal here is showing how to assemble
scene/actions/commands/observations/rewards/terminations as a readable local
MJLab task, not pretending we authored the robot XML from scratch.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.registry import register_mjlab_task
from go2_rl_skills_v1.task_families.locomotion import mdp
from go2_rl_skills_v1.task_families.locomotion.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg
from go2_rl_skills_v1.task_families.locomotion.mdp import UniformVelocityCommandCfg
from go2_rl_skills_v1.task_families.locomotion.rl import VelocityOnPolicyRunner
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from go2_rl_skills_v1.assets.robots import get_go2_robot_cfg

GO2_STAND_TASK_ID = "Go2RLSkills-Go2-Stand-FromScratch-v1"

# These names come from the reused Go2 asset. Keeping them local and explicit
# makes it easy for a newcomer to see where contact-based terms are wired.
FOOT_NAMES = ("FR", "FL", "RR", "RL")
FOOT_SITE_NAMES = FOOT_NAMES
FOOT_GEOM_NAMES = tuple(f"{name}_foot_collision" for name in FOOT_NAMES)

# A small nominal standing tolerance for the default joint posture. These values
# are adapted from the Go2 locomotion task, but kept here locally so the example
# can be read end-to-end without jumping across files.
GO2_STANDING_STD = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.05,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.10,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.15,
}


def go2_stand_from_scratch_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create a minimal flat-ground standing task for Go2.

    The environment keeps only the manager surfaces that are useful for teaching
    the pattern:
    - a flat scene with one robot and two contact sensors
    - a simple joint-position action
    - a command manager that always asks for zero base velocity
    - actor/critic observation groups
    - a short, readable reward dictionary
    - explicit terminations for timeout, bad orientation, and illegal contact

    The command manager is intentionally retained even though the commanded
    velocity is zero. That helps newcomers see where "task target" logic lives in
    a manager-based environment.
    """

    feet_ground_contact = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="geom", pattern=FOOT_GEOM_NAMES, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    nonfoot_ground_touch = ContactSensorCfg(
        name="nonfoot_ground_touch",
        primary=ContactMatch(
            mode="geom",
            entity="robot",
            pattern=r".*_collision\d*$",
            exclude=tuple(FOOT_GEOM_NAMES),
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )

    # Actor observations stay compact and policy-facing. Critic observations get
    # a little extra privileged information so value estimation is easier.
    actor_terms = {
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        ),
        "command": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-1.0, n_max=1.0),
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }
    critic_terms = {
        **actor_terms,
        "base_lin_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_lin_vel"},
            noise=Unoise(n_min=-0.3, n_max=0.3),
        ),
        "foot_contact": ObservationTermCfg(
            func=mdp.foot_contact,
            params={"sensor_name": feet_ground_contact.name},
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=mdp.foot_contact_forces,
            params={"sensor_name": feet_ground_contact.name},
        ),
    }

    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=not play,
            history_length=1,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
            history_length=1,
        ),
    }

    actions: dict[str, ActionTermCfg] = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=0.25,
            use_default_offset=True,
        )
    }

    # Zero-ranged velocity commands turn this into a standing task while still
    # showing newcomers where command sampling is configured.
    commands: dict[str, CommandTermCfg] = {
        "twist": UniformVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(4.0, 6.0),
            rel_standing_envs=1.0,
            rel_heading_envs=0.0,
            heading_command=False,
            debug_vis=False,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
    }

    events = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-0.25, 0.25),
                    "y": (-0.25, 0.25),
                    "z": (0.0, 0.0),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {},
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.0, 0.0),
                "velocity_range": (-0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
    }

    rewards = {
        # Keep the body upright. This is the simplest possible "don't fall over"
        # shaping signal and the easiest one to explain to a newcomer.
        "body_orientation_l2": RewardTermCfg(
            func=mdp.body_orientation_l2,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
        ),
        # Prefer the nominal standing joint posture.
        "pose": RewardTermCfg(
            func=mdp.variable_posture,
            weight=1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "command_name": "twist",
                "std_standing": GO2_STANDING_STD,
                "std_walking": GO2_STANDING_STD,
                "std_running": GO2_STANDING_STD,
                "walking_threshold": 0.1,
                "running_threshold": 1.5,
            },
        ),
        # Quiet body motion is desirable for standing.
        "body_ang_vel": RewardTermCfg(
            func=mdp.body_angular_velocity_penalty,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
        ),
        # Penalize jittery action changes.
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
        # Penalize unnecessary motion when the command says "stand still".
        "stand_still": RewardTermCfg(
            func=mdp.stand_still,
            weight=-1.0,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            },
        ),
        # Large negative cost when an episode terminates for failure.
        "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=mdp.bad_orientation,
            params={"limit_angle": math.radians(70.0)},
        ),
        "illegal_contact": TerminationTermCfg(
            func=mdp.illegal_contact,
            params={"sensor_name": nonfoot_ground_touch.name, "force_threshold": 10.0},
        ),
    }

    metrics = {
        "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
    }

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": get_go2_robot_cfg()},
            sensors=(feet_ground_contact, nonfoot_ground_touch),
            num_envs=1,
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        metrics=metrics,
        curriculum={},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base_link",
            distance=1.5,
            elevation=-10.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            nconmax=64,
            njmax=300,
            mujoco=MujocoCfg(
                timestep=0.005,
                iterations=10,
                ls_iterations=20,
                ccd_iterations=50,
            ),
            contact_sensor_maxmatch=64,
        ),
        decimation=4,
        episode_length_s=20.0 if not play else int(1e9),
    )

    if play:
        cfg.scene.num_envs = 1
        cfg.observations["actor"].enable_corruption = False
    else:
        cfg.scene.num_envs = 1024

    return cfg


def go2_stand_from_scratch_play_env_cfg() -> ManagerBasedRlEnvCfg:
    return go2_stand_from_scratch_env_cfg(play=True)


def go2_stand_from_scratch_rl_cfg():
    cfg = unitree_go2_ppo_runner_cfg()
    cfg.experiment_name = "go2_rl_skills_stand_from_scratch"
    cfg.max_iterations = 1500
    cfg.save_interval = 100
    return cfg


def register_tasks() -> None:
    try:
        register_mjlab_task(
            task_id=GO2_STAND_TASK_ID,
            env_cfg=go2_stand_from_scratch_env_cfg(),
            play_env_cfg=go2_stand_from_scratch_play_env_cfg(),
            rl_cfg=go2_stand_from_scratch_rl_cfg(),
            runner_cls=VelocityOnPolicyRunner,
        )
    except ValueError:
        pass
