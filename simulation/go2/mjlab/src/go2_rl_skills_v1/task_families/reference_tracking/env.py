"""Neutral Go2 scene and actor setup; callers supply motion and objectives."""

import copy
import math
from pathlib import Path
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig
from go2_rl_skills_v1.assets.robots import get_go2_robot_cfg
from go2_rl_skills_v1.task_families.locomotion import mdp
from .action import ReferenceCorrectionActionCfg
from .observations import reference_observation
from robot_types.reference_policy import ReferencePlaybackCfg


def reference_env_cfg(
    *,
    reference_path: Path,
    timing: ReferencePlaybackCfg,
    rewards: dict,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    robot = copy.deepcopy(get_go2_robot_cfg())
    feet = ContactSensorCfg(
        name="feet",
        primary=ContactMatch(
            mode="geom", pattern=(".*_foot_collision",), entity="robot"
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    nonfoot = ContactSensorCfg(
        name="nonfoot",
        primary=ContactMatch(
            mode="geom",
            pattern=r".*_collision\d*$",
            exclude=(".*_foot_collision",),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    terms = {
        name: ObservationTermCfg(func=reference_observation, params={"component": name})
        for name in (
            "gyro",
            "gravity",
            "q_error",
            "dq",
            "previous_action",
            "sin_phase",
            "cos_phase",
            "reference_delta",
        )
    }
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": robot},
            sensors=(feet, nonfoot),
            num_envs=1,
            extent=2.0,
        ),
        observations={
            "actor": ObservationGroupCfg(
                terms=terms,
                concatenate_terms=True,
                enable_corruption=False,
                history_length=0,
            ),
            "critic": ObservationGroupCfg(
                terms=terms,
                concatenate_terms=True,
                enable_corruption=False,
                history_length=0,
            ),
        },
        actions={
            "correction": ReferenceCorrectionActionCfg(
                reference_path=str(reference_path), timing=timing
            )
        },
        commands={},
        events={
            "reset_base": EventTermCfg(
                func=mdp.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {
                        "x": (-0.05, 0.05),
                        "y": (-0.05, 0.05),
                        "z": (0.0, 0.0),
                        "yaw": (-math.pi, math.pi),
                    },
                    "velocity_range": {},
                },
            ),
            "reset_joints": EventTermCfg(
                func=mdp.reset_joints_by_offset,
                mode="reset",
                params={
                    "position_range": (-0.025, 0.025),
                    "velocity_range": (0.0, 0.0),
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                },
            ),
        },
        rewards=rewards,
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "fell": TerminationTermCfg(
                func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
            ),
            "nonfoot_contact": TerminationTermCfg(
                func=mdp.illegal_contact,
                params={"sensor_name": "nonfoot", "force_threshold": 10.0},
            ),
        },
        metrics={},
        curriculum={},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base_link",
            distance=1.5,
        ),
        # Match the walking flat-training simulation capacity/solver settings.
        sim=SimulationCfg(
            nconmax=None,
            njmax=300,
            mujoco=MujocoCfg(
                timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=50
            ),
            contact_sensor_maxmatch=64,
        ),
        decimation=4,
        episode_length_s=timing.episode_duration_s,
    )
    cfg.scene.num_envs = 1 if play else 1024
    return cfg
