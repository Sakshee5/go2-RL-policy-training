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
| `Go2RLSkills-Go2-Locomotion-Bound-v1` | Experimental forward bound at 0.5–1.0 m/s with neutral posture |
| `Go2RLSkills-Go2-Marking-v1` | Nominal marking reference tracking |
| `Go2RLSkills-Go2-Marking-v1-Robust` | Robust marking variant |

Trot, pace, and bound share the task, play, and PPO factories in
`tasks/go2/locomotion.py`, with gait-specific reward callbacks in
`tasks/go2/locomotion_rewards.py`. Each gait uses `logs/rsl_rl/go2_locomotion_<gait>`.

For trot and pace, the intended training sequence is **V1 → V2 → V3**. All three stages use 50 actor inputs, with checkpoints every 100 iterations. V2 and V3 use curriculum start-step offsets of 158,400 and 230,400. The separate 47-input baseline cannot directly resume into this sequence.

Bound currently has only an experimental V1 task. Train it with the standard launcher:

```sh
./scripts/go2 train train Go2RLSkills-Go2-Locomotion-Bound-v1
```

Training uses the standard W&B logger by default; no separate sync process is needed.

Bound includes an independent hip-deviation cost to discourage front-leg cinching
and rear-leg splay. It allows 0.1 rad of deviation from each hip's nominal angle
before applying a squared penalty (weight -5), without restricting thigh/calf
motion. These are initial tuning values, not hardware-validated limits. Existing
exports are unchanged: retrain or fine-tune and compare stance, velocity tracking,
and falls before exporting a replacement. The reward is not a motor-target clamp.

Bound also penalizes feet approaching another leg's shank, using conservative
knee-to-foot capsules with a 4 cm surface-clearance target. The shaping geometry
is not an exact mesh-clearance guarantee. A separate robot-to-robot contact sensor
retains four physics samples per control step and penalizes self-contact forces
above 1 N. Ground-contact sensors and collision physics are unchanged. Both costs
are logged as episode metrics as well as rewards; the self-contact episode metric
is the maximum, so it indicates whether contact occurred anywhere in an episode.
A body-frame front/rear width-balance penalty allows a 3 cm difference before a
squared cost. It discourages solving clearance by splaying only the rear pair;
it does not lock the feet to one width or prescribe a swing trajectory.
An experimental body-frame roll-rate cost (weight -1) targets lateral rocking
without adding a penalty on the pitch cycle. Its effectiveness requires rollout
comparison; the presence of the reward does not establish deployment readiness.
Absolute joint mechanical power (watts) is logged across all legs. A weight
-0.002 power-cost experiment reduced rear reach and mechanical work in nominal
rollouts, but regressed timing or roll under delay. That cost is not enabled in
the default recipe; the diagnostic metric remains available.

Use `evaluation/go2/evaluate_bound.py --checkpoint PATH --output REPORT.json`
through the training launcher to compare fixed 0.5, 0.75, and 1.0 m/s rollouts.
It reports clearance cost, self-contact, tracking, stance slip, body angular motion,
foot forces, gait score, and terminations. `--geometry-audit` additionally measures
native collision-shape distances for one robot per speed at control steps. This
does not replace a physical deployment check or establish mesh clearance.
Pair-level diagnostics report hip-relative forward reach, fore-aft position range,
foot speed, vertical force, and absolute mechanical power. Position range includes
stance and swing across the measured window. Forces and power are sampled at
control steps; mechanical power is not a measurement of electrical consumption.
Stance slip uses the resolved contact-sensor order to match velocities to feet;
reports made before this correction are not comparable for that metric.
`--actuator-delay-steps 2` adds a fixed 10 ms actuator command delay for sensitivity
evaluation only. This is not a measurement of the physical robot's latency and
does not modify the registered training task.
`--speeds 1.0 1.25 1.5` probes other forward commands without changing the
training envelope. A successful probe does not establish higher-speed support.
The selected training checkpoint is `policies/go2/trot/model_12596.pt`; its deployment model is `model_12596.ts` in the same directory. Use `evaluation/go2/teleop_locomotion.py` or `evaluation/go2/render_locomotion_demo.py` for evaluation, and `training/recipes/go2/export_trot_torchscript.py` for export.

Trot and pace stages share their gait's V1 play configuration. Bound play uses
the same forward commands, reward settings, and contacts as bound training.
Deployment command limits and physics reconciliation remain separate work.

Export utilities live in [training recipes](../../../training/recipes/go2); rendering and evaluation scripts live in [evaluation](../../../evaluation/go2). Run them as `./scripts/go2 train python <script> --help` from the monorepo root to see their preserved arguments. Frozen marking input is under `data/motions/go2/marking`, and selected model bundles are under `policies/go2`.

Shared serialization/configuration comes from `robot_types`; shared raw Go2 geometry comes from `go2_description`. Training contact and actuator overlays remain here. The [physics reconciliation backlog](../../../docs/cleanup-backlog.md) explains the remaining deployment differences.
