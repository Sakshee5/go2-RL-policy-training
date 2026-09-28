"""Viser scene primitives for the Go2 pose editor.

This module only turns an already-achieved public pose into scene geometry.  It
does not own an editor session or perform kinematics/IK calculations.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import CANONICAL_FOOT_NAMES, GroundPlane, Pose
from .robot import Go2Robot


class RobotScene:
    """Compiled-MJCF Go2 meshes, fixed floor, and requested target controls."""

    def __init__(self, server: object, robot: Go2Robot, ground_plane: GroundPlane) -> None:
        self.server = server
        self.robot = robot
        self.ground_plane = ground_plane
        self._floor = self.server.scene.add_grid("/floor", width=2.0, height=1.6, cell_size=0.1,
                                                 plane="xy", position=(0.0, 0.0, 0.0))
        self.set_ground_plane(ground_plane)
        data = robot.forward_kinematics(robot.standing_pose())
        self._meshes: list[tuple[int, object]] = []
        for geom_id in range(robot.model.ngeom):
            mesh_id = robot.model.geom_dataid[geom_id]
            if mesh_id < 0:
                continue
            start, count = robot.model.mesh_vertadr[mesh_id], robot.model.mesh_vertnum[mesh_id]
            face_start, face_count = robot.model.mesh_faceadr[mesh_id], robot.model.mesh_facenum[mesh_id]
            vertices = robot.model.mesh_vert[start:start + count] * robot.model.mesh_scale[mesh_id]
            faces = robot.model.mesh_face[face_start:face_start + face_count]
            material = robot.model.geom_matid[geom_id]
            rgba = robot.model.mat_rgba[material] if material >= 0 else np.array((0.65, 0.65, 0.68, 1.0))
            handle = server.scene.add_mesh_simple(
                f"/go2/geom-{geom_id}", vertices=vertices, faces=faces,
                color=tuple((rgba[:3] * 255).astype(np.uint8)),
            )
            self._meshes.append((geom_id, handle))
        self._foot_markers = {
            name: server.scene.add_icosphere(f"/contacts/{name}", radius=0.013,
                                             color=(75, 220, 120))
            for name in CANONICAL_FOOT_NAMES
        }
        self.foot_gizmos = {
            name: server.scene.add_transform_controls(
                f"/targets/{name}", scale=0.16, disable_rotations=True, visible=False,
            )
            for name in CANONICAL_FOOT_NAMES
        }
        self.trunk_gizmo = server.scene.add_transform_controls(
            "/targets/trunk", scale=0.22, visible=False,
        )
        self._requested_markers = {
            name: server.scene.add_icosphere(f"/requested/{name}", radius=0.018,
                                             color=(255, 100, 70), visible=False)
            for name in CANONICAL_FOOT_NAMES
        }
        self._trunk_requested = server.scene.add_frame(
            "/requested/trunk", axes_length=0.10, axes_radius=0.008, visible=False,
        )
        self.render(robot.standing_pose())

    def render(self, pose: Pose, *, requested_foot_targets: Mapping[str, np.ndarray] | None = None,
               requested_base_position: np.ndarray | None = None,
               requested_base_quaternion_wxyz: np.ndarray | None = None,
               selected_foot: str | None = None, grounded: np.ndarray | None = None,
               pinned: np.ndarray | None = None) -> None:
        """Render achieved pose plus non-authoritative requested targets."""
        data = self.robot.forward_kinematics(pose)
        for geom_id, handle in self._meshes:
            handle.position = data.geom_xpos[geom_id]
            handle.wxyz = Rotation.from_matrix(data.geom_xmat[geom_id].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
        centres = self.robot.foot_centers(pose)
        contact = np.zeros(4, dtype=bool) if grounded is None else np.asarray(grounded, dtype=bool)
        pin_values = np.zeros(4, dtype=bool) if pinned is None else np.asarray(pinned, dtype=bool)
        for i, name in enumerate(CANONICAL_FOOT_NAMES):
            marker = self._foot_markers[name]
            marker.position = centres[i]
            marker.color = (255, 190, 45) if pin_values[i] else ((70, 220, 115) if contact[i] else (130, 150, 170))
        requested = requested_foot_targets or {}
        for name, marker in self._requested_markers.items():
            if name in requested:
                marker.position = requested[name]
                marker.visible = True
            else:
                marker.visible = False
        self._trunk_requested.visible = requested_base_position is not None
        if requested_base_position is not None:
            self._trunk_requested.position = requested_base_position
            if requested_base_quaternion_wxyz is not None:
                self._trunk_requested.wxyz = requested_base_quaternion_wxyz

    def set_foot_gizmo(self, name: str, position: np.ndarray, *, visible: bool = True) -> None:
        self.foot_gizmos[name].position = position
        self.foot_gizmos[name].visible = visible

    def set_trunk_gizmo(self, position: np.ndarray, quaternion_wxyz: np.ndarray, *, visible: bool = True) -> None:
        self.trunk_gizmo.position = position
        self.trunk_gizmo.wxyz = quaternion_wxyz
        self.trunk_gizmo.visible = visible

    def set_ground_plane(self, ground_plane: GroundPlane) -> None:
        """Place the visual grid on the saved plane rather than assuming Z=0."""
        normal = np.asarray(ground_plane.normal, dtype=float)
        self.ground_plane = ground_plane
        self._floor.position = -float(ground_plane.offset) * normal
        xyzw = Rotation.align_vectors(normal[None, :], np.array(((0.0, 0.0, 1.0),)))[0].as_quat()
        self._floor.wxyz = xyzw[[3, 0, 1, 2]]

    def clear_targets(self) -> None:
        for gizmo in self.foot_gizmos.values():
            gizmo.visible = False
        self.trunk_gizmo.visible = False
        for marker in self._requested_markers.values():
            marker.visible = False
        self._trunk_requested.visible = False
