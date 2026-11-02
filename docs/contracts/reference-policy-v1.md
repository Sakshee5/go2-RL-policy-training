# Named Go2 reference policies v1

A named action is an exported policy bundle plus a deployment catalog entry.
New motions using this ABI require no action-specific controller code. An
animator NPZ alone is not a policy. Other observation/action interfaces need a
separately implemented, versioned adapter.

## Bundle and identity

A bundle contains `model.ts`, `policy.yaml`, `metadata.json`, `reference.npz`,
and `provenance.json`. The five manifest keys are:

```yaml
model: model.ts
observation_adapter: go2_reference_v1
action_adapter: go2_reference_correction_v1
metadata: metadata.json
reference: reference.npz
```

Paths stay bundle-local. Metadata names the action (`action_name`), declares
`format_version: 1`, `playback_mode: once` or `cyclic`, and fixes the existing
56-value observation / 12-value correction ABI. Joint and foot order, standing
pose, limits, gains, effort limits, 0.25-radian correction scale and 0.02-second
policy period match the [marking ABI](marking-v1.md#observation-and-action).
Observation normalization remains disabled. Runtime checks NPZ content against
metadata/provenance `source_sha256` and model content against provenance
`model_sha256`. The reference must start at time zero and enter/return through
the supported standing pose.

Marking and tap use this same contract. The selected marking model and reference
are unchanged; its manifest and metadata now name the shared adapters. The old
`go2_marking_v1` / `go2_marking_correction_v1` adapters are rejected. There are no
old-module import aliases or legacy bundle-loader branches.

## Extended correction adapter

`go2_reference_correction_v2` supports an explicitly declared 0.35- or 0.40-radian correction scale. The
observation adapter, 56/12 dimensions, gains, joint limits, effort limits, and
policy period remain unchanged. The manifest explicitly selects this adapter;
metadata must declare the exact trained `action_scale` (0.35 or 0.40). The v1 adapter still requires 0.25.
The exporter requires the explicit `action_scale` in the saved training environment;
missing values are rejected rather than inferred. Evaluation and runtime use the same scale.
The bundle container retains `format_version: 1`. Older runtimes that do not
implement the v2 action adapter must reject these bundles.

## Playback clock

`robot_types.reference_policy.ReferencePlaybackCfg` is shared by training,
export validation and runtime. Metadata includes `source_duration`, `time_scale`,
`entry_hold_s`, `exit_hold_s`, `cycle_count` and `cycle_hold_s`:

- Source playback lasts `source_duration * time_scale` seconds per cycle.
- A grounded standing pause of `cycle_hold_s` follows each source cycle.
- Entry and exit holds occur once per requested sequence.
- Sequence duration is `entry_hold_s + cycle_count * (source_duration * time_scale + cycle_hold_s) + exit_hold_s`.
- Cyclic phase advances over the source plus its pause, then wraps to zero.
  Source time advances during source playback and clamps at its endpoint in
  the pause; reference joints use standing during pauses and outside playback.
- Actor correction history stays intact across cycles. It resets only when
  starting a new action sequence or canceling an interrupted state stream.

For a segmented reference, metadata additionally supplies both `loop_start_s`
and `loop_end_s`. The source before the loop is played once, the loop repeats,
and the source after it is played once. Loop endpoint joint/base poses must
match, with all feet grounded. The phase is zero during preparation, advances
0–1 over each loop (including an optional loop pause), and is one during the
return. A loop pause holds the shifted endpoint pose and remains active; it
does not select neutral standing. The duration is:

`entry_hold_s + loop_start_s*time_scale + cycle_count*((loop_end_s-loop_start_s)*time_scale+cycle_hold_s) + (source_duration-loop_end_s)*time_scale + exit_hold_s`.

Training may sample a per-environment count up to the cached maximum. It retains
the full authored return and uses a per-environment timeout. Export records the
maximum clock from training; runtime count selection does not change the loop
phase or source mapping. Early stop finishes the current loop and plays the
entire return segment before the final standing hold.

One-shot playback requires one cycle and no cycle pause. Runtime permits
`--action-cycles N` repetition only for a cyclic bundle. `Z`/`B` during a cyclic
sequence request stopping after the current cycle, authored return (if present), and final standing hold;
they do not abruptly restart its phase. State-stream interruption cancels the
sequence under the existing controller behavior.

## Adding another action

Export the matching checkpoint with `training/recipes/go2/export_reference_policy.py`.
Timing is read from the saved `params/env.yaml` beside the agent config (or
`--env-config`); pass the matching `--playback-mode once|cyclic`. The exporter
checks the source duration against that saved schedule. Add its directory to
`robots/go2/configs/actions.yaml`, with paths relative to that catalog. Select
it with `--action NAME`; `M` (or Joy-Con Y) triggers the selected action after
ramping and settling. The existing `--animation-bundle PATH` option also works.

Validate on the deployment simulator before a hardware trial. A training-scene
native rollout and a deployment-model/DDS smoke test are different evidence.
See [runtime instructions](../../robots/go2/runtime/README.md).

## Training ownership

`go2_rl_skills_v1.task_families.reference_tracking` owns the scene builder,
correction action, actor observations, reusable rewards/events, episode sampling,
export and native evaluation. It uses `robot_types.reference_policy.ReferencePlaybackCfg`
directly. `tasks/go2/marking.py` and `tasks/go2/tap.py` define independent reward
profiles over that scene; tap-specific objectives live in `tap_terms.py`.
`tasks/go2/reference_actions.py` supplies task IDs, factories, motion feet and
cyclic capabilities to registration and the evaluation CLI.

To add a reference action, freeze the authored JSON/NPZ and provenance under
`data/motions/go2/<name>`, define its environment/PPO configuration, and add one
`ReferenceAction` entry. Reuse the shared terms; put genuinely different motion
objectives alongside the new task. Export the trained checkpoint using the
shared exporter, then add its bundle to the deployment catalog. New policy
observation/output interfaces require a separate explicit adapter.

Old Python module paths are removed. Resume model/optimizer state through the
existing task IDs and current configuration; do not import callbacks serialized
under removed module names. The exporter reads saved YAML as plain data, so old
callback tags outside the selected timing/scale fields do not need import shims.
