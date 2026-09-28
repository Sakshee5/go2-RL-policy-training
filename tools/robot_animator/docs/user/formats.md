# Clip files

For recipients outside this repository, send the standalone [external data handoff](external-data-handoff.md) with the files.

Editable clips use JSON format version 1. The file records the Go2 canonical
joint and foot order, fixed ground plane, sample rate, and a nonempty ordered
list of whole-pose keyframes. Each keyframe has an `id`, `time`, nested `pose`
(`base_position`, `base_quaternion_wxyz`, `joint_positions`), four `grounded`
booleans, and an outgoing `transition` (`linear` or `smoothstep`). Times start
at zero and increase strictly. Quaternions are WXYZ and must already be
normalized. Keys may also contain `pin_targets`, an object mapping canonical foot names (FL, FR, RL, RR) to finite world XYZ anchors. Existing files without this field load with no pins. New saves include it. Grounded intent is independent of pinning; pin anchors apply only at the exact key timestamp, never between keys. Transient dragged targets and IK scope are not saved.

`load_clip(path, robot)` validates every required field and checks the source
against the supplied robot's names and joint limits. `save_clip(clip, path,
robot)` validates before writing; source values are written as supplied and
are never normalized or solved. Unknown JSON fields are ignored.

Dense exports are NumPy `.npz` files produced by
`export_npz(trajectory, path)`. They contain timestamps and achieved base and
joint poses, intended grounded flags, foot height errors, contact-satisfied
flags, solver-success flags, explicit names and version metadata, and the
ground plane. Additional `pinned` and `pin_position_errors` arrays have shape `(N,4)`; errors are nonnegative world-position distances in metres and zero for unpinned feet. `contact_satisfied` describes height constraints; `solver_success` includes both active height and pin constraints. Arrays are numeric or boolean and can be read with
`numpy.load(..., allow_pickle=False)`. Export validates dimensions, finite
values, timestamps, quaternion normalization, names, metadata, and plane
values. It writes the supplied trajectory directly; it does not regenerate or
solve motion. Because the format is Go2-only and the dense exporter has no
robot parameter, export checks joint bounds using the canonical Go2 adapter's
limits while writing no solver state.
