"""Project-owned vendored Unitree Go2 asset config.

Provenance:
- source repo: https://github.com/unitreerobotics/unitree_rl_mjlab
- source path: src/assets/robots/unitree_go2/
- source commit: a3cc612e9a3b13f365608121331e331d9f9dcc48
- vendored on: 2026-03-24

We keep this asset locally so the project can reference the Go2 simulation asset
without requiring `unitree_rl_mjlab` as an installed Python package.
"""

from pathlib import Path

import mujoco

from go2_description import GO2_XML
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##


assert GO2_XML.exists()


def get_spec() -> mujoco.MjSpec:
    """Load the vendored MJCF and its referenced assets.

    MJLab v1.3+ relies on MuJoCo's native `MjSpec.from_file` asset handling;
    manually populating `spec.assets` is both unnecessary and incompatible.
    """
    return mujoco.MjSpec.from_file(str(GO2_XML))


##
# Actuator config.
##

GO2_ACTUATOR_HIP = BuiltinPositionActuatorCfg(
    target_names_expr=(
        ".*hip_.*",
    ),
    stiffness=20.0,
    damping=1.0,
    effort_limit=23.5,
    armature=0.01,
)
GO2_ACTUATOR_THIGH = BuiltinPositionActuatorCfg(
    target_names_expr=(
        ".*thigh_.*",
    ),
    stiffness=20.0,
    damping=1.0,
    effort_limit=23.5,
    armature=0.01,
)
GO2_ACTUATOR_CALF = BuiltinPositionActuatorCfg(
    target_names_expr=(
        ".*calf_.*",
    ),
    stiffness=40.0,
    damping=2.0,
    effort_limit=45,
    armature=0.02,
)

##
# Keyframes.
##

INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.32),
    joint_pos={
        ".*thigh_joint": 0.9,
        ".*calf_joint": -1.8,
        ".*R_hip_joint": 0.1,
        ".*L_hip_joint": -0.1,
    },
    joint_vel={".*": 0.0},
)

##
# Collision config.
##

_foot_regex = "^[FR][LR]_foot_collision$"

FEET_ONLY_COLLISION = CollisionCfg(
    geom_names_expr=(_foot_regex,),
    contype=0,
    conaffinity=1,
    condim=3,
    priority=1,
    friction=(0.6,),
    solimp=(0.9, 0.95, 0.023),
)

FULL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={_foot_regex: 3, ".*_collision": 1},
    priority={_foot_regex: 1, ".*": 0},
    friction={_foot_regex: (0.6,)},
    solimp={_foot_regex: (0.9, 0.95, 0.023)},
    contype=1,
    conaffinity=0,
)

##
# Final config.
##

GO2_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        GO2_ACTUATOR_HIP,
        GO2_ACTUATOR_THIGH,
        GO2_ACTUATOR_CALF,
    ),
    soft_joint_pos_limit_factor=0.9,
)


def get_go2_robot_cfg() -> EntityCfg:
    """Return a fresh Go2 robot configuration instance."""
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=GO2_ARTICULATION,
    )


if __name__ == "__main__":
    import mujoco.viewer as viewer

    from mjlab.entity.entity import Entity

    robot = Entity(get_go2_robot_cfg())
    viewer.launch(robot.spec.compile())
