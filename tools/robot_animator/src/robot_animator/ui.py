"""Disposable Viser pose-authoring UI.

The viewer is deliberately a thin owner of handles, temporary targets, and
callbacks.  Sparse clip/session state and all pose solving remain in core
modules, making this class usable by the later timeline integration without
giving headless code a Viser dependency.
"""

from __future__ import annotations

import argparse
import threading
import time
from typing import Callable

import numpy as np

from .ik import SolveResult, solve_pose
from .motion import CANONICAL_FOOT_NAMES, Pose
from .robot import Go2Robot, load_go2
from .scene import RobotScene
from .session import EditorSession, initial_clip
from .settings import Settings


class PoseEditor:
    """Pose controls over one :class:`EditorSession`, reusable by T7.

    ``on_session_change`` is called exactly once after a UI operation which
    changes session state.  It is intentionally not called while merely
    reflecting values into controls, so a timeline can refresh/regenerate only
    when the session itself says its cache is invalid.
    """

    def __init__(self, session: EditorSession, robot: Go2Robot, server: object | None = None,
                 on_session_change: Callable[[], None] | None = None) -> None:
        if session.robot is not robot:
            raise ValueError("session and robot must refer to the same Go2Robot")
        if server is None:
            import viser
            server = viser.ViserServer()
        self.server = server
        self.session = session
        self.robot = robot
        self.on_session_change = on_session_change
        self.lock = threading.RLock()
        self._suppress = False
        self._selected_foot = "RL"
        self._scope = "whole_body"
        self._pins = np.zeros(4, dtype=bool)
        self._pin_targets: dict[str, np.ndarray] = {}
        self._foot_target: np.ndarray | None = None
        self._trunk_position_target: np.ndarray | None = None
        self._trunk_orientation_target: np.ndarray | None = None
        self._last_result: SolveResult | None = None
        self.scene = RobotScene(server, robot, session.clip.ground_plane)
        self._build_gui()
        self._register_scene_callbacks()
        self.refresh()

    def _build_gui(self) -> None:
        gui = self.server.gui
        with gui.add_folder("Pose authoring"):
            self.status = gui.add_markdown("Select **Begin edit** to pose the selected source key.")
            self.preview_status = gui.add_markdown("")
            self.begin_button = gui.add_button("Begin edit selected key")
            self.cancel_button = gui.add_button("Cancel edit")
            self.update_button = gui.add_button("Update selected key")
            self.add_time = gui.add_number("Add key at time (s)", initial_value=0.5, min=0.0, step=0.05)
            self.add_button = gui.add_button("Commit add at time")
            self.scope = gui.add_dropdown("IK scope", ("whole_body", "selected_leg"), initial_value="whole_body")
            self.foot = gui.add_dropdown("Selected foot", CANONICAL_FOOT_NAMES, initial_value="RL")
            self.grounded = gui.add_checkbox("Selected foot grounded", initial_value=True)
            self.pin = gui.add_checkbox("Pinned at this key", initial_value=False)
            self.solve_contacts_button = gui.add_button("Solve contacts")
        with gui.add_folder("Selected foot target (m)"):
            self.foot_xyz = [gui.add_number(axis, initial_value=0.0, step=0.005) for axis in ("Foot X", "Foot Y", "Foot Z")]
        with gui.add_folder("Trunk target (world)"):
            self.trunk_xyz = [gui.add_number(axis, initial_value=0.0, step=0.005) for axis in ("Trunk X", "Trunk Y", "Trunk Z")]
            self.trunk_wxyz = [gui.add_number(axis, initial_value=value, step=0.01) for axis, value in zip(("Trunk W", "Trunk Xq", "Trunk Yq", "Trunk Zq"), (1.0, 0.0, 0.0, 0.0))]
            self.solve_trunk_button = gui.add_button("Solve trunk target")
        with gui.add_folder("Direct joint adjustment (no IK)", expand_by_default=False):
            self.joints = [gui.add_slider(name, min=float(low), max=float(high), step=0.005,
                                          initial_value=float((low + high) / 2.0))
                           for name, (low, high) in zip(self.robot.joint_names, self.robot.joint_limits)]
        self.begin_button.on_click(lambda _: self._guarded(self.begin_edit))
        self.cancel_button.on_click(lambda _: self._guarded(self.cancel_edit))
        self.update_button.on_click(lambda _: self._guarded(self.commit_update))
        self.add_button.on_click(lambda _: self._guarded(self.commit_add))
        self.solve_contacts_button.on_click(lambda _: self._guarded(self.solve_contacts))
        self.solve_trunk_button.on_click(lambda _: self._guarded(self.solve_trunk))
        self.scope.on_update(lambda _: self._guarded(self._set_scope))
        self.foot.on_update(lambda _: self._guarded(self._set_selected_foot))
        self.grounded.on_update(lambda _: self._guarded(self._set_grounded))
        self.pin.on_update(lambda _: self._guarded(self._set_pin))
        for control in self.foot_xyz:
            control.on_update(lambda _: self._guarded(self._numeric_foot_target))
        for control in (*self.trunk_xyz, *self.trunk_wxyz):
            control.on_update(lambda _: self._guarded(self._numeric_trunk_target))
        for index, control in enumerate(self.joints):
            control.on_update(lambda _, index=index: self._guarded(lambda: self._set_joint(index)))

    def _register_scene_callbacks(self) -> None:
        for name, gizmo in self.scene.foot_gizmos.items():
            gizmo.on_update(lambda _, name=name: self._guarded(lambda: self._gizmo_foot_target(name)))
        self.scene.trunk_gizmo.on_update(lambda _: self._guarded(self._gizmo_trunk_target))
        @self.server.on_client_connect
        def _camera(client: object) -> None:
            client.camera.position = (1.1, 1.0, 0.72)
            client.camera.look_at = (0.0, 0.0, 0.20)
            client.camera.up = (0.0, 0.0, 1.0)

    def _guarded(self, callback: Callable[[], None]) -> None:
        with self.lock:
            if self._suppress:
                return
            try:
                callback()
            except Exception as exc:  # Browser interactions must remain recoverable.
                self._set_status(f"### Pose editing error\n{type(exc).__name__}: {exc}")

    def _set_status(self, content: str) -> None:
        self.status.content = content

    def _notify_session_change(self) -> None:
        if self.on_session_change is not None:
            self.on_session_change()

    def _active_pose(self) -> Pose:
        working = self.session.working_pose
        if working is not None:
            return working
        selected = self.session.selected_key_id
        if selected is None:
            cached = self.session.trajectory
            if self.session.playhead_index is not None and cached is not None:
                return cached.pose_at(self.session.playhead_index)
            raise RuntimeError("select a source key or scrub a ready cached sample before editing")
        return next(key.pose for key in self.session.clip.keyframes if key.id == selected)

    def _reset_transient(self) -> None:
        self._pins[:] = False
        self._pin_targets.clear()
        self._foot_target = None
        self._trunk_position_target = None
        self._trunk_orientation_target = None
        self._last_result = None
        self.scene.clear_targets()

    def _restore_working_pins(self) -> None:
        """Mirror persisted key anchors into the editor-only visible pin state."""
        pins = self.session.working_pin_targets
        self._pin_targets = {} if pins is None else {name: value.copy() for name, value in pins.items()}
        self._pins[:] = [name in self._pin_targets for name in CANONICAL_FOOT_NAMES]

    def begin_edit(self) -> None:
        self.session.begin_edit_key()
        self._reset_transient()
        self._restore_working_pins()
        self._set_status("### Editing selected key\nMove a foot or trunk target, adjust a joint directly, then explicitly commit or cancel.")
        self.refresh()
        self._notify_session_change()

    def begin_edit_sample(self, index: int | None = None) -> None:
        """Start an explicit edit from a cached sample; used by T7 scrubbing."""
        self.session.begin_edit_sample(index)
        self._reset_transient()
        self._restore_working_pins()
        self._set_status("### Editing scrubbed sample\nThis working pose will become a new key only when you explicitly commit add.")
        self.refresh()
        self._notify_session_change()

    def cancel_edit(self) -> None:
        self.session.cancel_edit()
        self._reset_transient()
        self._set_status("### Edit canceled\nThe source clip and current cached preview are unchanged.")
        self.refresh()
        self._notify_session_change()

    def commit_update(self) -> None:
        warning = self._unmet_commit_warning()
        self.session.commit_update()
        self._reset_transient()
        self._set_status("### Key updated\n" + (warning or "Achieved pose and contact intent committed."))
        self.refresh()
        self._notify_session_change()

    def commit_add(self) -> None:
        warning = self._unmet_commit_warning()
        key_id = self.session.commit_add(float(self.add_time.value))
        self._reset_transient()
        self._set_status(f"### Key {key_id} added\n" + (warning or "Achieved pose and contact intent committed."))
        self.refresh()
        self._notify_session_change()

    def _unmet_commit_warning(self) -> str | None:
        pose = self._active_pose()
        grounded = self.session.working_grounded
        assert grounded is not None
        plane = self.session.clip.ground_plane
        errors = (np.asarray(plane.normal) @ self.robot.foot_centers(pose).T
                  + float(plane.offset) - self.robot.foot_radii)
        tolerance = Settings().contact_tolerance_m
        unmet = np.asarray(grounded, dtype=bool) & (np.abs(errors) > tolerance)
        pins = self.session.working_pin_targets or {}
        centres = self.robot.foot_centers(pose)
        missed_pins = [name for name, target in pins.items()
                       if np.linalg.norm(centres[CANONICAL_FOOT_NAMES.index(name)] - target) > tolerance]
        if np.any(unmet) or missed_pins:
            details: list[str] = []
            if np.any(unmet):
                names = ", ".join(name for name, value in zip(CANONICAL_FOOT_NAMES, unmet) if value)
                details.append(f"ground surface errors above {tolerance * 1000:.1f} mm: {names}")
            if missed_pins:
                details.append(f"pinned anchor residuals above {tolerance * 1000:.1f} mm: {', '.join(missed_pins)}")
            return "Committed with unmet constraints: " + "; ".join(details) + ". Anchors and achieved pose were retained."
        return None

    def _set_scope(self) -> None:
        self._scope = str(self.scope.value)
        self.refresh()

    def _set_selected_foot(self) -> None:
        if str(self.foot.value) != self._selected_foot:
            self._foot_target = None
        self._selected_foot = str(self.foot.value)
        self.refresh()

    def _set_grounded(self) -> None:
        if self.session.edit_origin is None:
            return
        values = self.session.working_grounded
        assert values is not None
        values[CANONICAL_FOOT_NAMES.index(self._selected_foot)] = bool(self.grounded.value)
        self.session.set_working_grounded(values)
        self._working_changed()
        self.refresh()

    def _set_pin(self) -> None:
        if self.session.edit_origin is None:
            return
        index = CANONICAL_FOOT_NAMES.index(self._selected_foot)
        self._pins[index] = bool(self.pin.value)
        pins = self.session.working_pin_targets
        assert pins is not None
        if self._pins[index]:
            pins[self._selected_foot] = self.robot.foot_centers(self._active_pose())[index]
        else:
            pins.pop(self._selected_foot, None)
        self.session.set_working_pin_targets(pins)
        self._restore_working_pins()
        self._working_changed()
        self.refresh()

    def _project_grounded_target(self, target: np.ndarray) -> np.ndarray:
        grounded = self.session.working_grounded
        index = CANONICAL_FOOT_NAMES.index(self._selected_foot)
        if grounded is None or not grounded[index]:
            return target
        plane = self.session.clip.ground_plane
        normal = np.asarray(plane.normal, dtype=float)
        return target - normal * (float(normal @ target + plane.offset - self.robot.foot_radii[index]))

    def _numeric_foot_target(self) -> None:
        if self.session.edit_origin is None or self._pins[CANONICAL_FOOT_NAMES.index(self._selected_foot)]:
            return
        self._trunk_position_target = None
        self._trunk_orientation_target = None
        self._foot_target = self._project_grounded_target(np.array([item.value for item in self.foot_xyz], dtype=float))
        self._solve(foot_target=True)

    def _gizmo_foot_target(self, name: str) -> None:
        if name != self._selected_foot or self.session.edit_origin is None or self._pins[CANONICAL_FOOT_NAMES.index(name)]:
            return
        self._trunk_position_target = None
        self._trunk_orientation_target = None
        self._foot_target = self._project_grounded_target(np.asarray(self.scene.foot_gizmos[name].position, dtype=float))
        self._solve(foot_target=True)

    def _numeric_trunk_target(self) -> None:
        if self.session.edit_origin is None:
            return
        self._foot_target = None
        self._trunk_position_target = np.array([item.value for item in self.trunk_xyz], dtype=float)
        quaternion = np.array([item.value for item in self.trunk_wxyz], dtype=float)
        norm = float(np.linalg.norm(quaternion))
        if norm <= 1e-9:
            raise ValueError("trunk WXYZ target must have nonzero norm")
        self._trunk_orientation_target = quaternion / norm
        self._solve(trunk_target=True)

    def _gizmo_trunk_target(self) -> None:
        if self.session.edit_origin is None:
            return
        self._foot_target = None
        self._trunk_position_target = np.asarray(self.scene.trunk_gizmo.position, dtype=float)
        quaternion = np.asarray(self.scene.trunk_gizmo.wxyz, dtype=float)
        self._trunk_orientation_target = quaternion / np.linalg.norm(quaternion)
        self._solve(trunk_target=True)

    def _set_joint(self, index: int) -> None:
        if self.session.edit_origin is None:
            return
        pose = self._active_pose()
        joints = np.asarray(pose.joint_positions, dtype=float).copy()
        joints[index] = float(self.joints[index].value)
        self.session.set_working_pose(Pose(np.asarray(pose.base_position), np.asarray(pose.base_quaternion_wxyz), joints))
        self._working_changed()
        self.refresh()

    def _working_changed(self) -> None:
        """Replace stale solve diagnostics after a direct working-buffer edit."""
        self._last_result = None
        grounded = self.session.working_grounded
        if grounded is None:
            self._set_status("### Working pose changed\nNot solved; begin an edit before setting contact intent.")
            return
        plane = self.session.clip.ground_plane
        errors = (np.asarray(plane.normal) @ self.robot.foot_centers(self._active_pose()).T
                  + float(plane.offset) - self.robot.foot_radii)
        display = ", ".join(f"{name}: {value * 1000:.1f} mm"
                            for name, value in zip(CANONICAL_FOOT_NAMES, errors))
        self._set_status("### Working pose/contact intent changed\n"
                         f"Not solved. Current foot surface errors: {display}. "
                         "Use **Solve contacts** to reconcile enabled constraints.")

    def solve_contacts(self) -> None:
        if self.session.edit_origin is None:
            raise RuntimeError("begin an edit before solving contacts")
        self._foot_target = None
        self._trunk_position_target = None
        self._trunk_orientation_target = None
        self._solve()

    def solve_trunk(self) -> None:
        if self.session.edit_origin is None:
            raise RuntimeError("begin an edit before solving trunk target")
        self._numeric_trunk_target()

    def _solve(self, *, foot_target: bool = False, trunk_target: bool = False) -> None:
        pose = self._active_pose()
        targets = self.session.working_pin_targets or {}
        if foot_target and self._foot_target is not None:
            targets[self._selected_foot] = self._foot_target
        result = solve_pose(
            self.robot, pose, self.session.clip.ground_plane, self.session.working_grounded,
            foot_targets=targets or None,
            base_position_target=self._trunk_position_target if trunk_target else None,
            base_orientation_target=self._trunk_orientation_target if trunk_target else None,
            scope="whole_body" if trunk_target else self._scope,
            selected_foot=None if trunk_target or self._scope == "whole_body" else self._selected_foot,
            reference=pose,
        )
        self.session.set_working_pose(result.pose)
        self._last_result = result
        self._set_status(self._diagnostics(result))
        self.refresh()

    def _diagnostics(self, result: SolveResult) -> str:
        targets = ", ".join(f"{name}: {error * 1000:.1f} mm" for name, error in result.foot_target_errors.items()) or "none"
        heights = ", ".join(f"{name}: {error * 1000:.1f} mm" for name, error in zip(CANONICAL_FOOT_NAMES, result.foot_height_errors))
        return ("### IK diagnostics\n"
                f"**constraints met:** {result.success}  |  **optimizer converged:** {result.optimizer_success}\n\n"
                f"Foot target residuals: {targets}\n\n"
                f"Foot surface errors: {heights}\n\n"
                f"Base position: {result.base_position_error_m * 1000:.1f} mm; orientation: "
                f"{np.degrees(result.base_orientation_error_rad):.2f}°\n\n{result.message}")

    def render_pose(self, pose: Pose, *, discrepancy_reference: Pose | None = None,
                    pinned: np.ndarray | None = None) -> None:
        """Render a supplied preview/cache pose; T7 may supply its source reference."""
        with self.lock:
            discrepancy = ""
            if discrepancy_reference is not None:
                position = float(np.linalg.norm(np.asarray(pose.base_position) - np.asarray(discrepancy_reference.base_position)))
                joints = float(np.max(np.abs(np.asarray(pose.joint_positions) - np.asarray(discrepancy_reference.joint_positions))))
                discrepancy = f"\n\nPreview/source difference: base {position * 1000:.1f} mm, max joint {np.degrees(joints):.2f}°."
            grounded = self._display_grounded()
            self.scene.render(pose, grounded=grounded,
                              pinned=self._pins if pinned is None else np.asarray(pinned, dtype=bool))
            if discrepancy_reference is not None:
                first = np.asarray(pose.base_quaternion_wxyz, dtype=float)
                second = np.asarray(discrepancy_reference.base_quaternion_wxyz, dtype=float)
                orientation = np.degrees(2.0 * np.arccos(np.clip(abs(float(first @ second)), -1.0, 1.0)))
                self.preview_status.content = (f"Preview/source difference: base {position * 1000:.1f} mm, "
                                               f"orientation {orientation:.2f}°, max joint {np.degrees(joints):.2f}°.")
            else:
                self.preview_status.content = ""

    def _display_grounded(self) -> np.ndarray | None:
        grounded = self.session.working_grounded
        if grounded is not None:
            return grounded
        if self.session.selected_key_id is not None:
            return np.asarray(next(key.grounded for key in self.session.clip.keyframes
                                   if key.id == self.session.selected_key_id), dtype=bool)
        cached = self.session.trajectory
        if cached is not None and self.session.playhead_index is not None:
            return np.asarray(cached.grounded)[self.session.playhead_index]
        return None

    def refresh(self) -> None:
        """Synchronize controls and scene after session or T7 state changes."""
        with self.lock:
            pose = self._active_pose()
            grounded = self._display_grounded()
            if self.session.edit_origin is not None:
                self._restore_working_pins()
            elif self.session.selected_key_id is not None:
                key = next(item for item in self.session.clip.keyframes if item.id == self.session.selected_key_id)
                self._pin_targets = {name: np.asarray(target, dtype=float).copy() for name, target in key.pin_targets.items()}
                self._pins[:] = [name in self._pin_targets for name in CANONICAL_FOOT_NAMES]
            index = CANONICAL_FOOT_NAMES.index(self._selected_foot)
            centres = self.robot.foot_centers(pose)
            self._suppress = True
            try:
                editing = self.session.edit_origin is not None
                self.begin_button.disabled = editing
                self.cancel_button.disabled = not editing
                self.update_button.disabled = not (editing and self.session.edit_origin == "key")
                self.add_button.disabled = not editing
                self.solve_contacts_button.disabled = not editing
                self.solve_trunk_button.disabled = not editing
                self.grounded.disabled = not editing
                self.pin.disabled = not editing
                for control in (*self.foot_xyz, *self.trunk_xyz, *self.trunk_wxyz, *self.joints):
                    control.disabled = not editing
                self.grounded.value = bool(grounded[index]) if grounded is not None else False
                self.pin.value = bool(self._pins[index])
                target = self._foot_target if self._foot_target is not None else centres[index]
                for control, value in zip(self.foot_xyz, target): control.value = float(value)
                for control, value in zip(self.trunk_xyz, pose.base_position): control.value = float(value)
                for control, value in zip(self.trunk_wxyz, pose.base_quaternion_wxyz): control.value = float(value)
                for control, value in zip(self.joints, pose.joint_positions): control.value = float(value)
                self.scene.set_ground_plane(self.session.clip.ground_plane)
                for name, gizmo in self.scene.foot_gizmos.items():
                    gizmo.visible = name == self._selected_foot and editing and not self._pins[index]
                self.scene.set_foot_gizmo(self._selected_foot, target, visible=editing and not self._pins[index])
                self.scene.set_trunk_gizmo(np.asarray(pose.base_position), np.asarray(pose.base_quaternion_wxyz), visible=editing)
                self.scene.render(pose, requested_foot_targets={self._selected_foot: target} if self._foot_target is not None else None,
                                  requested_base_position=self._trunk_position_target,
                                  requested_base_quaternion_wxyz=self._trunk_orientation_target,
                                  selected_foot=self._selected_foot if editing else None,
                                  grounded=grounded, pinned=self._pins)
            finally:
                self._suppress = False

    def close(self) -> None:
        """Release the disposable Viser server when the embedding application exits."""
        stop = getattr(self.server, "stop", None)
        if callable(stop):
            stop()


def main() -> None:
    """Launch a temporary single-key posing session for manual authoring."""
    parser = argparse.ArgumentParser(description="Go2 Viser pose editor")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    import viser
    robot = load_go2()
    server = viser.ViserServer(port=args.port)
    PoseEditor(EditorSession(initial_clip(robot), robot), robot, server)
    print(f"Go2 pose editor running on port {args.port}; Ctrl-C to stop.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
