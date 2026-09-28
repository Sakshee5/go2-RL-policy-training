"""Direct MuJoCo adapter for the supplied Go2 MJCF.

This module owns the model-specific mapping.  It deliberately has no UI
dependency; callers work with the public motion records instead of MuJoCo
``qpos`` arrays unless they need rendering data.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .motion import CANONICAL_FOOT_NAMES, CANONICAL_JOINT_NAMES, GroundPlane, Pose, validate_pose


from go2_description import GO2_XML as _MJCF_PATH
_STANCE_COPLANAR_TOLERANCE_M = 1e-3


class Go2Robot:
    """The single supported robot and its canonical Go2 mapping."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        joint_ids = [
            joint_id
            for joint_id in range(model.njnt)
            if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        names = tuple(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            for joint_id in joint_ids
        )
        if names != CANONICAL_JOINT_NAMES:
            raise ValueError("supplied MJCF hinge names do not match canonical Go2 order")
        self.joint_names = names
        self.foot_names = CANONICAL_FOOT_NAMES
        self._joint_qposadr = np.asarray([model.jnt_qposadr[item] for item in joint_ids], dtype=int)
        self.joint_limits = np.asarray([model.jnt_range[item] for item in joint_ids], dtype=float).copy()
        if self.joint_limits.shape != (12, 2) or not np.all(np.isfinite(self.joint_limits)):
            raise ValueError("supplied MJCF has invalid Go2 joint limits")

        self._site_ids: dict[str, int] = {}
        radii: list[float] = []
        for name in self.foot_names:
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_foot_collision")
            if site_id < 0 or geom_id < 0 or model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_SPHERE:
                raise ValueError(f"supplied MJCF is missing spherical collision/site for {name}")
            radius = float(model.geom_size[geom_id, 0])
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError(f"supplied MJCF has invalid foot radius for {name}")
            self._site_ids[name] = site_id
            radii.append(radius)
        self.foot_radii = np.asarray(radii, dtype=float)
        self._standing_pose = self._make_standing_pose()
        self.fixed_ground_plane = GroundPlane(normal=np.array((0.0, 0.0, 1.0)), offset=0.0)

    def _make_standing_pose(self) -> Pose:
        qpos = np.zeros(self.model.nq, dtype=float)
        qpos[:3] = (0.0, 0.0, 0.32)
        qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        for index, name in enumerate(self.joint_names):
            if "thigh" in name:
                value = 0.9
            elif "calf" in name:
                value = -1.8
            else:
                value = -0.1 if "L_" in name else 0.1
            if not self.joint_limits[index, 0] <= value <= self.joint_limits[index, 1]:
                raise ValueError(f"standing value for {name} falls outside supplied MJCF limits")
            qpos[self._joint_qposadr[index]] = value
        # The supplied model is Z-up.  Freeze the scene plane once after placing
        # the symmetric stance so its spherical surfaces, rather than centres,
        # sit at z=0.
        centres = self._foot_centers_qpos(qpos)
        qpos[2] += float(np.mean(self.foot_radii - centres[:, 2]))
        centres = self._foot_centers_qpos(qpos)
        surface_heights = centres[:, 2] - self.foot_radii
        if float(np.ptp(surface_heights)) > _STANCE_COPLANAR_TOLERANCE_M:
            raise ValueError("initial Go2 stance foot surfaces are not coplanar")
        if float(np.max(np.abs(surface_heights))) > _STANCE_COPLANAR_TOLERANCE_M:
            raise ValueError("could not normalize initial Go2 stance floor to z=0")
        return self.qpos_to_pose(qpos)

    def pose_to_qpos(self, pose: Pose) -> NDArray[np.float64]:
        """Convert a validated public pose to an independent MuJoCo qpos array."""
        validate_pose(pose, self.joint_limits)
        qpos = np.zeros(self.model.nq, dtype=float)
        qpos[:3] = np.asarray(pose.base_position, dtype=float)
        qpos[3:7] = np.asarray(pose.base_quaternion_wxyz, dtype=float)
        qpos[self._joint_qposadr] = np.asarray(pose.joint_positions, dtype=float)
        return qpos

    def qpos_to_pose(self, qpos: ArrayLike) -> Pose:
        """Convert a model qpos into the public WXYZ pose convention."""
        values = np.asarray(qpos, dtype=float)
        if values.shape != (self.model.nq,) or not np.all(np.isfinite(values)):
            raise ValueError(f"qpos must be finite with shape ({self.model.nq},)")
        pose = Pose(values[:3].copy(), values[3:7].copy(), values[self._joint_qposadr].copy())
        validate_pose(pose, self.joint_limits)
        return pose

    def forward_kinematics(self, pose: Pose) -> mujoco.MjData:
        """Return fresh MuJoCo FK data for rendering or inspection."""
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.pose_to_qpos(pose)
        mujoco.mj_forward(self.model, data)
        return data

    def _foot_centers_qpos(self, qpos: NDArray[np.float64]) -> NDArray[np.float64]:
        data = mujoco.MjData(self.model)
        data.qpos[:] = qpos
        mujoco.mj_forward(self.model, data)
        return np.asarray([data.site_xpos[self._site_ids[name]].copy() for name in self.foot_names], dtype=float)

    def foot_centers(self, pose: Pose) -> NDArray[np.float64]:
        """Return world-space spherical-foot centres in FL, FR, RL, RR order."""
        return self._foot_centers_qpos(self.pose_to_qpos(pose))

    def standing_pose(self) -> Pose:
        """Return a copy-like immutable record for the normalized four-foot stance."""
        pose = self._standing_pose
        return Pose(
            np.asarray(pose.base_position, dtype=float).copy(),
            np.asarray(pose.base_quaternion_wxyz, dtype=float).copy(),
            np.asarray(pose.joint_positions, dtype=float).copy(),
        )


def load_go2() -> Go2Robot:
    """Compile the supplied Go2 MJCF directly, without importing mjlab."""
    if not _MJCF_PATH.is_file():
        raise FileNotFoundError(f"supplied Go2 MJCF not found at {_MJCF_PATH}")
    return Go2Robot(mujoco.MjModel.from_xml_path(str(_MJCF_PATH)))
