"""Small single-process Viser application for clip workflow and playback."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from .motion import Pose, interpolate_keyframes
from .robot import Go2Robot, load_go2
from .serialization import export_npz, load_clip, save_clip
from .session import EditorSession, initial_clip
from .settings import Settings
from .trajectory import generate_trajectory
from .ui import PoseEditor


class TimelineController:
    """Viewer glue for source-key operations and the one authoritative cache."""

    def __init__(self, session: EditorSession, robot: Go2Robot, editor: PoseEditor) -> None:
        self.session, self.robot, self.editor = session, robot, editor
        self.lock = editor.lock
        self._suppress = False
        self._playing = False
        self._repeat = False
        self._last_tick: float | None = None
        self._playback_time: float | None = None
        self._duplicate_user_value = False
        self._build_gui()
        self.editor.on_session_change = self.after_editor_action
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def _build_gui(self) -> None:
        gui = self.editor.server.gui
        with gui.add_folder("Clip and playback", order=-10):
            self.cache_status = gui.add_markdown("### Preview dirty\nSelect **Generate preview** for timed playback, scrub, and export.")
            self.generate_button = gui.add_button("Generate preview")
            self.key_list = gui.add_markdown("")
            self.key = gui.add_dropdown("Keyframe", tuple(key.id for key in self.session.clip.keyframes),
                                        initial_value=self.session.selected_key_id)
            self.previous_button = gui.add_button("Previous key")
            self.next_button = gui.add_button("Next key")
            self.key_id = gui.add_text("Key name", initial_value=str(self.session.selected_key_id))
            self.rename_button = gui.add_button("Rename key")
            self.key_time = gui.add_number("Key time (s)", initial_value=0.0, min=0.0, step=0.05)
            self.transition = gui.add_dropdown("Transition", ("linear", "smoothstep"), initial_value="smoothstep")
            self.sample_rate = gui.add_number("Sample rate (Hz)", initial_value=50.0, min=0.1, step=1.0)
            self.sample_rate_button = gui.add_button("Set sample rate")
            self.select_button = gui.add_button("Select key")
            self.retime_button = gui.add_button("Retime key")
            self.duplicate_time = gui.add_number("Duplicate at time (s)", initial_value=0.5, min=0.0, step=0.001)
            self.duplicate_button = gui.add_button("Duplicate key")
            self.delete_button = gui.add_button("Delete key")
            self.undo_button = gui.add_button("Undo")
            self.redo_button = gui.add_button("Redo")
            self.play_button = gui.add_button("Play")
            self.start_button = gui.add_button("Start")
            self.repeat = gui.add_checkbox("Repeat", initial_value=False)
            self.scrub_time = gui.add_number("Scrub time (s)", initial_value=0.0, min=0.0, step=0.001)
            self.scrub_button = gui.add_button("Scrub nearest sample")
            self.edit_sample_button = gui.add_button("Begin edit scrubbed sample")
        with gui.add_folder("Local files"):
            self.source_path = gui.add_text("Source JSON path", initial_value="clip.json")
            self.save_button = gui.add_button("Save source JSON")
            self.load_button = gui.add_button("Load source JSON")
            self.export_path = gui.add_text("Cached NPZ path", initial_value="clip.npz")
            self.export_button = gui.add_button("Export cached NPZ")
        self.key.on_update(lambda _: self._guarded(lambda: self.select_key(str(self.key.value))))
        self.duplicate_time.on_update(lambda _: self._guarded(self._mark_duplicate_time_entered))
        self.rename_button.on_click(lambda _: self._guarded(self.rename))
        self.transition.on_update(lambda _: self._guarded(self.set_transition))
        self.sample_rate_button.on_click(lambda _: self._guarded(lambda: self.set_sample_rate(float(self.sample_rate.value))))
        self.select_button.on_click(lambda _: self._guarded(lambda: self.select_key(str(self.key.value))))
        self.previous_button.on_click(lambda _: self._guarded(lambda: self.step_key(-1)))
        self.next_button.on_click(lambda _: self._guarded(lambda: self.step_key(1)))
        self.retime_button.on_click(lambda _: self._guarded(self.retime))
        self.duplicate_button.on_click(lambda _: self._guarded(self.duplicate))
        self.delete_button.on_click(lambda _: self._guarded(self.delete))
        self.undo_button.on_click(lambda _: self._guarded(self.undo))
        self.redo_button.on_click(lambda _: self._guarded(self.redo))
        self.play_button.on_click(lambda _: self._guarded(self.toggle_play))
        self.start_button.on_click(lambda _: self._guarded(self.start))
        self.repeat.on_update(lambda _: self._guarded(lambda: setattr(self, "_repeat", bool(self.repeat.value))))
        self.scrub_button.on_click(lambda _: self._guarded(lambda: self.scrub_time_value(float(self.scrub_time.value))))
        self.edit_sample_button.on_click(lambda _: self._guarded(self.begin_edit_sample))
        self.generate_button.on_click(lambda _: self._guarded(self.regenerate))
        self.save_button.on_click(lambda _: self._guarded(lambda: self.save_source(str(self.source_path.value))))
        self.load_button.on_click(lambda _: self._guarded(lambda: self.load_source(str(self.source_path.value))))
        self.export_button.on_click(lambda _: self._guarded(lambda: self.export_cache(str(self.export_path.value))))

    def _guarded(self, callback: object) -> None:
        with self.lock:
            if self._suppress:
                return
            try:
                callback()  # type: ignore[operator]
            except Exception as exc:
                self._pause()
                self.cache_status.content = f"### Workflow error\n{type(exc).__name__}: {exc}"

    def _mark_duplicate_time_entered(self) -> None:
        self._duplicate_user_value = True

    def _reference_at(self, timestamp: float) -> Pose:
        keys = self.session.clip.keyframes
        times = np.asarray([key.time for key in keys])
        index = int(np.searchsorted(times, timestamp, side="left"))
        if index < len(keys) and timestamp == times[index]:
            return keys[index].pose
        return interpolate_keyframes(keys[index - 1], keys[index], timestamp)

    def _render_index(self, index: int) -> None:
        trajectory = self.session.trajectory
        if trajectory is None:
            return
        timestamp = float(np.asarray(trajectory.timestamps)[index])
        self.editor.render_pose(trajectory.pose_at(index), discrepancy_reference=self._reference_at(timestamp),
                                pinned=np.zeros(4, dtype=bool) if trajectory.pinned is None else np.asarray(trajectory.pinned)[index])
        grounded = np.asarray(trajectory.grounded)[index]
        current = np.asarray(trajectory.foot_height_errors)[index]
        contacts = np.asarray(trajectory.contact_satisfied)[index]
        pinned = np.zeros(4, dtype=bool) if trajectory.pinned is None else np.asarray(trajectory.pinned)[index]
        pin_errors = np.zeros(4, dtype=float) if trajectory.pin_position_errors is None else np.asarray(trajectory.pin_position_errors)[index]
        active_errors = np.abs(current[grounded])
        max_error = 0.0 if not len(active_errors) else float(np.max(active_errors))
        current_failed = ", ".join(name for name, enabled, satisfied in zip(("FL", "FR", "RL", "RR"), grounded, contacts)
                                   if enabled and not satisfied) or "none"
        failed = int(np.count_nonzero(~np.asarray(trajectory.solver_success, dtype=bool)))
        pin_text = ", ".join(f"{name}: {error * 1000:.1f} mm" for name, enabled, error in zip(("FL", "FR", "RL", "RR"), pinned, pin_errors)
                             if enabled) or "none"
        pin_failed = ", ".join(name for name, enabled, error in zip(("FL", "FR", "RL", "RR"), pinned, pin_errors)
                               if enabled and error > Settings().contact_tolerance_m) or "none"
        self.cache_status.content = (f"### Cache ready — {len(np.asarray(trajectory.timestamps))} samples\n"
                                     f"Current timestamp: {timestamp:.3f} s; flagged samples: {failed}; "
                                     f"grounded max residual: {max_error * 1000:.1f} mm; current failed feet: {current_failed}; "
                                     f"pin residuals: {pin_text}; pin failures: {pin_failed}; "
                                     f"solver success: {bool(np.asarray(trajectory.solver_success)[index])}")

    def regenerate(self) -> None:
        """Explicitly generate the authoritative timed preview from current source."""
        with self.lock:
            if self.session.edit_origin is not None:
                raise RuntimeError("commit or cancel the active edit before generating preview")
            self._pause()
            revision = self.session.begin_generation()
            self.cache_status.content = "### Cache generating\nGenerating current source; no previous preview is current."
            self._render_source_key(self.session.selected_key_id)
            self.refresh()
            try:
                result = generate_trajectory(self.session.clip, self.robot)
                self.session.set_generated(result, revision)
            except Exception as exc:
                self.session.set_generation_failed(str(exc), revision)
                self._render_source_key(self.session.selected_key_id)
                self.refresh()
                return
            self._render_source_key(self.session.selected_key_id)
            self.refresh()

    def after_editor_action(self) -> None:
        """Editor hook: edits and commits stay raw until explicit generation."""
        with self.lock:
            if self.session.edit_origin is not None:
                self._pause()
                self.refresh()
                return
            if self.session.selected_key_id is not None:
                self._render_source_key(self.session.selected_key_id)
            elif self.session.trajectory is not None and self.session.playhead_index is not None:
                self._render_index(self.session.playhead_index)
            self.refresh()

    def select_key(self, key_id: str) -> None:
        self._pause()
        self.session.select_key(key_id)
        self._duplicate_user_value = False
        self._render_source_key(key_id)
        self.refresh()

    def step_key(self, direction: int) -> None:
        keys = self.session.clip.keyframes
        selected = self.session.selected_key_id or keys[0].id
        index = next(index for index, key in enumerate(keys) if key.id == selected)
        self.select_key(keys[(index + direction) % len(keys)].id)

    def _render_source_key(self, key_id: str | None) -> None:
        selected = key_id or self.session.clip.keyframes[0].id
        if self.session.selected_key_id is None:
            self.session.select_key(selected)
        key = next(item for item in self.session.clip.keyframes if item.id == selected)
        self.editor.refresh()
        pin_markers = np.asarray([name in key.pin_targets for name in ("FL", "FR", "RL", "RR")], dtype=bool)
        self.editor.render_pose(key.pose, pinned=pin_markers)
        pins = ", ".join(key.pin_targets) or "none"
        self.editor.preview_status.content = ("Raw authored source key (not corrected preview) — "
                                              f"pinned feet: {pins}. Generate preview, then use time controls for corrected samples.")
        if self.session.cache_state == "ready":
            trajectory = self.session.trajectory
            assert trajectory is not None
            failed = int(np.count_nonzero(~np.asarray(trajectory.solver_success, dtype=bool)))
            state = (f"Cache ready — {len(np.asarray(trajectory.timestamps))} samples; "
                     f"flagged samples: {failed}. Displaying raw source key.")
        elif self.session.cache_state == "failed":
            state = f"Preview failed; displaying raw source key. {self.session.cache_error or ''}"
        elif self.session.cache_state == "generating":
            state = "Preview generating; displaying raw source key."
        else:
            state = "Preview dirty; displaying raw source key. Select Generate preview for timed controls."
        self.cache_status.content = f"### {state}"

    def scrub_index(self, index: int, *, pause: bool = True) -> None:
        if pause:
            self._pause()
        self.session.scrub(index)
        self._render_index(index)
        self.refresh()

    def scrub_time_value(self, timestamp: float, *, pause: bool = True) -> None:
        trajectory = self.session.trajectory
        if trajectory is None:
            raise RuntimeError("a ready cache is required to scrub")
        times = np.asarray(trajectory.timestamps, dtype=float)
        self.scrub_index(int(np.argmin(np.abs(times - timestamp))), pause=pause)

    def begin_edit_sample(self) -> None:
        self._pause()
        self.editor.begin_edit_sample()

    def set_transition(self) -> None:
        self._pause()
        self.session.set_transition(str(self.key.value), str(self.transition.value))
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def set_sample_rate(self, rate: float) -> None:
        self._pause()
        self.session.set_sample_rate_hz(rate)
        self._duplicate_user_value = False
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def retime(self) -> None:
        self._pause()
        self.session.retime_key(str(self.key.value), float(self.key_time.value))
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def duplicate(self) -> None:
        self._pause()
        self.session.duplicate_key(str(self.key.value), float(self.duplicate_time.value))
        self._duplicate_user_value = False
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def rename(self) -> None:
        self._pause()
        self.session.rename_key(str(self.key.value), str(self.key_id.value))
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def delete(self) -> None:
        self._pause()
        self.session.delete_key(str(self.key.value))
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def undo(self) -> None:
        self._pause()
        self.session.undo()
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def redo(self) -> None:
        self._pause()
        self.session.redo()
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def save_source(self, path: str) -> None:
        self._pause()
        save_clip(self.session.clip, Path(path), self.robot)
        self.cache_status.content = f"### Saved source\n{path}"

    def load_source(self, path: str) -> None:
        self._pause()
        clip = load_clip(Path(path), self.robot)  # Parse before replacing current document.
        self.session.replace_clip(clip)
        self._render_source_key(self.session.selected_key_id)
        self.refresh()

    def export_cache(self, path: str) -> None:
        self._pause()
        trajectory = self.session.trajectory
        if trajectory is None:
            raise RuntimeError("generate a ready cache before export")
        export_npz(trajectory, Path(path))
        self.cache_status.content = f"### Exported current cached samples\n{path}"

    def _pause(self) -> None:
        self._playing = False
        self._last_tick = None
        self._playback_time = None
        self.play_button.label = "Play"

    def toggle_play(self) -> None:
        if self.session.edit_origin is not None:
            raise RuntimeError("commit or cancel the active edit before playback")
        if self.session.trajectory is None:
            raise RuntimeError("a ready cache is required for playback")
        self._playing = not self._playing
        self._last_tick = time.monotonic()
        self._playback_time = self.session.playhead_time
        self.play_button.label = "Pause" if self._playing else "Play"

    def start(self) -> None:
        trajectory = self.session.trajectory
        if trajectory is None:
            return
        self._pause()
        self.session.scrub(0)
        self._playback_time = 0.0
        self._render_index(0)
        self.refresh()

    def tick(self, now: float | None = None) -> None:
        with self.lock:
            if not self._playing or self.session.edit_origin is not None:
                return
            trajectory = self.session.trajectory
            if trajectory is None:
                self._pause()
                return
            current = time.monotonic() if now is None else now
            prior = current if self._last_tick is None else self._last_tick
            target = (self.session.playhead_time if self._playback_time is None else self._playback_time) + max(0.0, current - prior)
            self._last_tick = current
            final = float(np.asarray(trajectory.timestamps)[-1])
            if target >= final:
                if self._repeat: target = 0.0
                else:
                    self._pause()
                    target = final
            self._playback_time = target
            index = int(np.argmin(np.abs(np.asarray(trajectory.timestamps, dtype=float) - target)))
            self.session.scrub(index)
            self._render_index(index)
            self.editor.begin_button.disabled = True
            self._suppress = True
            try: self.scrub_time.value = self.session.playhead_time
            finally: self._suppress = False

    def refresh(self) -> None:
        with self.lock:
            self._suppress = True
            try:
                editing = self.session.edit_origin is not None
                generating = self.session.cache_state == "generating"
                busy = editing or generating
                keys = self.session.clip.keyframes
                self.key.options = tuple(key.id for key in keys)
                selected = self.session.selected_key_id or keys[0].id
                self.key.value = selected
                source = next(key for key in keys if key.id == selected)
                self.key_id.value = source.id
                self.key_time.value, self.transition.value = float(source.time), source.transition
                self.sample_rate.value = float(self.session.clip.sample_rate_hz)
                if not self._duplicate_user_value:
                    self.duplicate_time.value = self.session.suggest_duplicate_time(selected)
                self.key_list.content = "\n".join(f"`{key.id}` — {key.time:.3f} s" for key in keys)
                trajectory = self.session.trajectory
                ready = trajectory is not None
                self.scrub_button.disabled = not ready or busy
                self.edit_sample_button.disabled = not ready or busy
                for item in (self.key, self.key_id, self.rename_button, self.key_time, self.transition, self.select_button,
                             self.previous_button, self.next_button, self.retime_button,
                             self.duplicate_time, self.duplicate_button, self.delete_button, self.undo_button,
                             self.redo_button, self.sample_rate, self.sample_rate_button, self.play_button, self.start_button, self.repeat, self.scrub_time,
                             self.source_path, self.save_button, self.load_button, self.export_path, self.generate_button):
                    item.disabled = busy
                self.export_button.disabled = not ready or busy
                for item in (self.play_button, self.start_button, self.repeat, self.scrub_time):
                    item.disabled = not ready or busy
                self.editor.begin_button.disabled = busy or self.session.selected_key_id is None
                self.delete_button.disabled = busy or source.time == 0.0
                self.undo_button.disabled = busy or not self.session.can_undo
                self.redo_button.disabled = busy or not self.session.can_redo
                if trajectory is not None:
                    actual = self.session.playhead_time
                    self.scrub_time.value = actual
            finally:
                self._suppress = False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Go2 clip authoring and playback")
    parser.add_argument("source", nargs="?", type=Path, help="optional editable source JSON")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    import viser
    robot = load_go2()
    clip = load_clip(args.source, robot) if args.source else initial_clip(robot)
    session = EditorSession(clip, robot)
    server = viser.ViserServer(port=args.port)
    editor = PoseEditor(session, robot, server)
    controller = TimelineController(session, robot, editor)
    print(f"Go2 clip editor running on port {args.port}; Ctrl-C to stop.")
    try:
        while True:
            controller.tick()
            time.sleep(0.03)
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
