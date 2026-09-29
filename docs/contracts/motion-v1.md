# Motion format v1

This note accompanies a Go2 editable JSON clip and/or its generated NumPy
`.npz` file. It is sufficient to consume the data without this repository. All
lengths are metres, angles are radians, and times are seconds. Coordinates are
right-handed with Z up. The only supported `robot_id` is `go2`.

Use the NPZ as the authoritative achieved reference trajectory for training or
playback. It contains the configurations actually retained after bounded
contact/pin correction. The JSON is authoritative editable source: it records
the authored poses, timing, contact intent, and key-time anchors. Regenerating
an identical NPZ from JSON alone requires the matching Go2 model, joint limits,
foot geometry, solver settings, and core implementation; this document cannot
reproduce that numerical process by itself.

## Dense NPZ contents

Load with `numpy.load(path, allow_pickle=False)`. These are all 16 fields:

| Field | Shape and type | Meaning |
| --- | --- | --- |
| `format_version` | scalar integer | Format version, currently `1`. |
| `robot_id` | scalar Unicode string | `go2`. |
| `joint_names` | `(12,)` Unicode | Explicit order for joint columns. |
| `foot_names` | `(4,)` Unicode | Explicit order for foot columns. |
| `ground_plane_normal` | `(3,)` float | Unit world normal `n`. |
| `ground_plane_offset` | scalar float | Plane offset `d`. |
| `timestamps` | `(N,)` float | Strictly increasing sample times; use these values, not a presumed fixed step. |
| `joint_positions` | `(N,12)` float | Achieved hinge positions in `joint_names` order. |
| `base_positions` | `(N,3)` float | Achieved floating-base/trunk-origin world position; it is not a centre-of-mass field. |
| `base_quaternions_wxyz` | `(N,4)` float | Normalized WXYZ base orientation mapping base-local vectors into world. |
| `grounded` | `(N,4)` bool | Desired ground-height constraint intent in `foot_names` order. |
| `foot_height_errors` | `(N,4)` float | Achieved signed spherical-foot surface height errors. |
| `contact_satisfied` | `(N,4)` bool | Height constraint result, or true for a free foot. |
| `solver_success` | `(N,)` bool | All active ground-height and pin constraints met at that sample. |
| `pinned` | `(N,4)` bool | A key-time anchor was active at this exact generated sample. |
| `pin_position_errors` | `(N,4)` float | Achieved world-position distance to an active pin anchor; zero for unpinned feet. |

The canonical orders are:

```text
joint_names: FL_hip_joint, FL_thigh_joint, FL_calf_joint,
             FR_hip_joint, FR_thigh_joint, FR_calf_joint,
             RL_hip_joint, RL_thigh_joint, RL_calf_joint,
             RR_hip_joint, RR_thigh_joint, RR_calf_joint
foot_names:  FL, FR, RL, RR
```

The floor equation is `n · p + d = 0`. Each supplied Go2 foot is a sphere with
radius `0.022 m`; its signed surface height is `n · centre + d - 0.022`.
`grounded` is requested intent, not contact detection. Read
`contact_satisfied` and `foot_height_errors` to assess the achieved result.
Likewise, `pinned` and `pin_position_errors` are independent diagnostics. An
NPZ preserves a pin residual, not the anchor's XYZ target vector.
Ground and pin satisfaction use a `0.001 m` tolerance in the current generator.
Positive height error means above the floor; negative means penetration.
Neither a true satisfaction flag nor `solver_success` establishes physical contact,
balance, or tracking feasibility. Legacy version-1 NPZ files can omit both pin
arrays; interpret missing pin fields as all false/all zero. Names are scalar/array
Unicode, not pickled objects. Read scalar metadata with `.item()`.

```python
import numpy as np

with np.load("motion.npz", allow_pickle=False) as motion:
    assert motion["format_version"].item() == 1
    assert motion["robot_id"].item() == "go2"
    joint_names = motion["joint_names"].tolist()  # Map by name into your model.
    foot_names = motion["foot_names"].tolist()
    t = motion["timestamps"]
    q_joint = motion["joint_positions"]
    base_xyz = motion["base_positions"]
    base_wxyz = motion["base_quaternions_wxyz"]
    active_ground = motion["grounded"]
    good_ground = motion["contact_satisfied"]
    active_pin = motion.get("pinned", np.zeros_like(active_ground))
    pin_error_m = motion.get("pin_position_errors", np.zeros(active_ground.shape))
    flagged = ~motion["solver_success"]
```

## Editable JSON and generation semantics

Version-1 JSON has top-level `format_version`, `robot_id`, `joint_names`,
`foot_names`, `ground_plane` (`normal`, `offset`), `sample_rate_hz`, and
`keyframes`. Each keyframe has a stable `id`, nonnegative `time`, `pose`
(`base_position`, `base_quaternion_wxyz`, `joint_positions`), four Boolean
`grounded` values, outgoing `transition` (`linear` or `smoothstep`), and an
optional `pin_targets` object. Its keys are foot names and values are world XYZ
anchor vectors for foot sphere centres, not sole surface points. Grounding and
pinning are independent; an airborne foot may be pinned. Older JSON may omit
`pin_targets`; interpret that as `{}`. Pose array dimensions match the NPZ row
dimensions; JSON arrays are lists. IDs are unique nonblank strings and all
numeric values must be finite; sample rate is positive and quaternions normalized.

Keys are strictly time ordered and begin at zero. Between keys, translation and
joints interpolate jointly and orientation uses shortest-arc WXYZ SLERP. The
outgoing transition selects either linear progress or smoothstep
`3u² - 2u³`. Samples begin on the regular `1/sample_rate_hz` grid, include all
authored key times and the final time exactly, remove grid duplicates, and are
then sorted. Consequently adjacent timestamps can be shorter than the nominal
sample period.

At an exact key timestamp, that key's `grounded` values and `pin_targets`
apply. In an open interval, a foot is grounded only when both endpoint keys
are grounded. Pins never interpolate or carry across an interval, even if both
endpoints contain an anchor. The JSON contains neither the Go2 model nor mesh,
joint limits, velocities, accelerations, torques, forces, contact impulses, or
derivatives. Treat it as a kinematic reference dataset with irregularly spaced
timestamps, not as a dynamics rollout or a fixed-dt control trace.

The NPZ also omits the robot model and dynamics quantities. Supply a matching Go2
model separately for FK/simulation, map joints by name, and adapt quaternion order
to your simulator explicitly. If resampling or deriving velocities for training,
use actual timestamps and quaternion-aware rotations; do not linearly blend contact
flags or extend a key-only pin into an interval. Keep the original NPZ as the
reference when evaluating any resampling approximation.

## Serialization API

`robot_types.serialization.load_clip(path, robot)` validates JSON against the supplied robot names and limits. `save_clip(clip, path, robot)` validates and writes source values without normalizing or solving; unknown JSON fields are ignored on load.

`export_npz(trajectory, path)` validates and writes the supplied dense trajectory without regeneration. It checks array dimensions, finite values, timestamps, quaternion normalization, names, metadata, plane values, and canonical Go2 joint bounds. It does not save transient editor targets, IK scope, or solver state.
