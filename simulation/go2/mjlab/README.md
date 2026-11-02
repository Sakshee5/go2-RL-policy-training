# Go2 training with MJLab

This package owns the Go2 MJLab tasks and training integration. Its Python import remains `go2_rl_skills_v1` and its MJLab task discovery entry point remains registered.

From the monorepo root:

```sh
./scripts/bootstrap.sh train
./scripts/go2 train list-envs
./scripts/go2 train train --help
./scripts/go2 train python -m pytest simulation/go2/mjlab/tests
```

CUDA (`cu128`, `.venv-cu128`) is the default installation. The root training launcher uses GPU 0 when CUDA is available and falls back to CPU otherwise. Use `GO2_TRAIN_EXTRA=cpu` for both bootstrap and launcher for a smaller CPU-only installation (`.venv`). Explicit `--gpu-ids None` forces CPU execution even in the CUDA environment; explicit GPU requests are preserved and fail normally if unavailable. The CUDA stack preserves the inherited Torch constraint; changing it requires validation against the target host.

| Task ID | Purpose |
| --- | --- |
| `Go2RLSkills-Go2-Locomotion-Trot-Baseline-v1` | Separate 47-input trot baseline |
| `Go2RLSkills-Go2-Stand-FromScratch-v1` | Stand training example |
| `Go2RLSkills-Go2-Locomotion-Trot-v1` | Trot with velocity, pitch, roll, and height commands |
| `Go2RLSkills-Go2-Locomotion-Trot-v2` | Speed curriculum up to 2 m/s |
| `Go2RLSkills-Go2-Locomotion-Trot-v3` | Speed curriculum with pitch, roll, and height authority |
| `Go2RLSkills-Go2-Locomotion-Pace-v1` | Pace with velocity, pitch, roll, and height commands |
| `Go2RLSkills-Go2-Locomotion-Pace-v2` | Pace speed curriculum up to 2 m/s |
| `Go2RLSkills-Go2-Locomotion-Pace-v3` | Pace speed curriculum with posture authority |
| `Go2RLSkills-Go2-Tap-v1` | Front-right tap reference tracking |
| `Go2RLSkills-Go2-Marking-v1` | Nominal marking reference tracking |
| `Go2RLSkills-Go2-Marking-v1-Robust` | Robust marking variant |

Trot and pace share the stage, play, and PPO factories in `tasks/go2/locomotion.py`. Gait definitions supply offsets in FR, FL, RR, RL order: trot `(0.0, 0.5, 0.5, 0.0)` and pace `(0.0, 0.5, 0.0, 0.5)`. Pace uses the separate experiment directory `logs/rsl_rl/go2_locomotion_pace`; all other stage settings match trot.

The intended training sequence is **V1 → V2 → V3**. All three stages use 50 actor inputs and the experiment directory `logs/rsl_rl/go2_locomotion_trot`, with checkpoints every 100 iterations. V2 and V3 use curriculum start-step offsets of 158,400 and 230,400. The separate 47-input baseline cannot directly resume into this sequence.

The selected training checkpoint is `policies/go2/trot/model_12596.pt`; its deployment model is `model_12596.ts` in the same directory. Use `evaluation/go2/teleop_locomotion.py` or `evaluation/go2/render_locomotion_demo.py` for evaluation, and `training/recipes/go2/export_trot_torchscript.py` for export.

For each gait, all three stages share its V1 play configuration. Stage-specific play settings, deployment command limits, and physics reconciliation remain separate work.

Export utilities live in [training recipes](../../../training/recipes/go2); rendering and evaluation scripts live in [evaluation](../../../evaluation/go2). Run them as `./scripts/go2 train python <script> --help` from the monorepo root to see their preserved arguments. Frozen marking input is under `data/motions/go2/marking`, and selected model bundles are under `policies/go2`.

Shared serialization/configuration comes from `robot_types`; shared raw Go2 geometry comes from `go2_description`. Training contact and actuator overlays remain here. The [physics reconciliation backlog](../../../docs/cleanup-backlog.md) explains the remaining deployment differences.

## Front-right tap

`Go2RLSkills-Go2-Tap-v1` trains from scratch against
`data/motions/go2/tap/tap.npz` (the frozen authored input, with JSON and provenance).
The default source is 1.9 s, played at original speed between 0.50 s entry and
0.75 s exit holds. The actor retains the 56-input/12-output correction interface,
but uses front-right joint, clearance, lift contact, body height and standing pose rewards.
Runs log to the W&B project `go2-tap` by default. Simulator physics come from the shared reference-tracking scene without overrides. No marking checkpoint is loaded.

```sh
./scripts/go2 train train Go2RLSkills-Go2-Tap-v1 --gpu-ids '[0]' \
  --agent.seed 42 --agent.run-name tap-fresh42 --log-root outputs/training
./scripts/go2 train python evaluation/go2/evaluate_go2_marking.py --task tap \
  --checkpoint <run>/model_999.pt --agent-config <run>/params/agent.yaml \
  --output outputs/training/tap-evaluation.json --video outputs/training/tap.mp4
```

Use `--zero-correction` instead of checkpoint arguments to measure untrained
reference playback. Native evaluation reports `fr_joint_rmse` and front-right
clearance, alongside completion, return stance, slip, drift and effort. The
inherited marking thresholds are diagnostics; inspect the rendered tap too.
The marking bundle and new tap/action exports all use the [named reference-policy contract](../../../docs/contracts/reference-policy-v1.md)
and `training/recipes/go2/export_reference_policy.py`, which reads timing from
the saved training configuration. Runtime selects these bundles through the
action catalog; see [simulator and hardware testing](../../../robots/go2/runtime/README.md).

### Segmented repeated tap training

`Go2RLSkills-Go2-Tap-Cyclic-v1` uses one preparation, a loopable tap, and one
return to neutral. The actor ABI, PD gains, and simulator physics are unchanged.
The frozen source and matching `tap.playback.json` are checked in under
`data/motions/go2/tap/`; the manifest binds the loop boundaries to
the NPZ SHA-256 so an edited reference cannot silently use stale timing.

| Source interval | Reference motion |
| --- | --- |
| 0.00–0.50 s | Shift 2 cm backward and 3 cm left, torso level, four feet planted |
| 0.50–0.60 s | Settle in the shifted stance |
| 0.60–0.90 s | Lift FR to 3 cm |
| 0.90–1.20 s | Lower FR to the ground |
| 1.20–1.40 s | Grounded pause in the shifted stance |
| 1.40–1.90 s | Return to neutral |

The cyclic task starts at the authored standing height (about 29.5 cm),
removing the inherited 2.5 cm airborne reset drop. Joint reset noise is retained.
It penalizes the worst support-foot XY displacement from its
physical-episode anchor (2 cm scale, weight -4.5); anchors persist across taps.
Its training-only critic appends seven values: three support displacements,
three body linear velocities, and body/reference XY error. The deployed actor
remains 56 inputs and 12 outputs. Older 56-input critic checkpoints require an
explicit training initialization conversion; actor exports are unchanged.
Enable training videos with `--video True --video-length 600 --video-interval 2400`.
The RSL-RL logger uploads completed MP4 recordings to W&B under `video`.
Use `--gpu-ids None` for CPU training; EGL video rendering may still use graphics
hardware. Judge candidates using complete 10-tap evaluations and worst-foot
displacement, not the generic evaluator's completion-only acceptance flag.

Only `[0.60, 1.40]` repeats: 0.8 s per tap. Every training reset independently
samples an inclusive uniform count from 3 to 10. Shorter episodes skip the extra
loop copies and play the full return and final hold before a timeout (with value
bootstrapping). No simulator or correction-history reset occurs between taps.
The 0.50 s entry hold and 0.75 s exit hold happen once. Training episodes last
4.75–10.35 s; playback/native evaluation uses a deterministic five taps (6.35 s).
The saved maximum count is 10; exported runtime bundles can select a count with
`--action-cycles N`, using the same segmented clock.

Support-foot anchors persist for the entire physical episode. Body XY excursion
is measured relative to the authored, heading-rotated weight shift, with 2 cm
allowance and a squared cost beyond it. Existing contact, lift, support-slip,
body-motion, and joint rewards remain in use. A feasible animation is a training
reference, not proof of learned-policy or hardware stability.

```sh
./scripts/go2 train train Go2RLSkills-Go2-Tap-Cyclic-v1 --gpu-ids '[0]' \
  --agent.seed 73 --agent.run-name tap-segmented-seed73 --log-root outputs/training
./scripts/go2 train python evaluation/go2/evaluate_go2_marking.py --task tap-cyclic --cycles 10 \
  --checkpoint <run>/model_999.pt --agent-config <run>/params/agent.yaml \
  --seed 20261029 --output outputs/training/tap-cyclic-evaluation.json \
  --video outputs/training/tap-cyclic.mp4
```

Use a fresh run for this changed reference and phase schedule. Old tap bundles
keep their frozen reference and timing; do not replace an old bundle's NPZ.
Native evaluation measures each loop window separately, excluding the initial
weight transfer. Check every tap's clearance and the complete return, together
with body tilt, support-foot drift, and perturbation recovery. Completion alone
is not a stability or hardware-readiness gate.

Cyclic tap training uses a 0.40-radian correction range, exported as
`go2_reference_correction_v2`. This gives the support calves more correction
headroom while retaining the original PD gains, joint bounds and effort limits.
Older checkpoints retain their saved 0.25- or 0.35-radian range during evaluation/export.

Cyclic tap training also samples sliding friction from 0.3–0.8 per environment
on both the floor and robot geoms, and scales actuator stiffness
and damping together by 0.8–1.2 per environment. These startup variations are training-only; play/native
evaluation and exported deployment gains retain their nominal values. Compare
nominal, low-friction and motor-gain sensitivity reports before deployment.

The cyclic clearance reward uses a 1 cm error scale to discourage excessive lift
as motor response varies; the authored tap height remains 3 cm.

### Adding another reference action

Use `task_families/reference_tracking` for the scene, correction action,
observations, rewards, events, export and evaluation. Give the new action its
own reward profile and add its factories, task ID, motion foot and cyclic flag
to `tasks/go2/reference_actions.py`. The same registry feeds task discovery and
`evaluate_go2_marking.py --task`; the CLI filename is retained, while its
selection is generic. See the [action contract](../../../docs/contracts/reference-policy-v1.md#training-ownership)
for the complete asset-to-deployment path. Marking/tap training task IDs and
56-value actor / 12-value correction ordering remain unchanged.

The selected deployable cyclic tap is checked in at `policies/go2/tap-v1` and
selected with `--action tap --action-cycles N`. Both one-shot and cyclic training
task IDs remain available for experiments; they do not imply separate release
catalog entries. Local runs and older exports stay under ignored `outputs/`.
