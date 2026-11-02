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
| `Go2RLSkills-Go2-Tap-v1` | Single-tap reference tracking |
| `Go2RLSkills-Go2-Tap-Cyclic-v1` | Repeated tap reference tracking |
| `Go2RLSkills-Go2-Locomotion-Bound-v1` | Experimental forward bound at 0.5–1.0 m/s with neutral posture |
| `Go2RLSkills-Go2-Locomotion-Pronk-v1` | Synchronized four-leg hopping with posture commands |
| `Go2RLSkills-Go2-Locomotion-Pronk-v2` | Pronk speed curriculum |
| `Go2RLSkills-Go2-Locomotion-Pronk-v3` | Pronk speed curriculum with posture authority |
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

Training uses the standard W&B logger. Bound restricts commands to forward motion
at 0.5–1.0 m/s with neutral posture and no speed curriculum. Its contact settings
and self-contact sensor are configured in `_configure_forward_bound`; gait-specific
reward weights live in `tasks/go2/locomotion_rewards.py`. The additional costs target
hip deviation, foot/shank clearance, front/rear width imbalance, roll, and self-contact.
Mechanical power is logged as a diagnostic only.

For quantitative checkpoint comparisons:

```sh
./scripts/go2 train python evaluation/go2/evaluate_bound.py --checkpoint PATH --output REPORT.json
```

The report includes tracking, gait, clearance, contact, slip, body motion, and
front/rear leg diagnostics at 0.5, 0.75, and 1.0 m/s. Optional `--speeds`,
`--actuator-delay-steps`, and `--geometry-audit` support sensitivity checks; see
`--help`. Clearance uses simplified collision geometry, and power is mechanical,
not electrical. Evaluation overrides do not expand the training envelope or
establish hardware readiness. Retrain or fine-tune to apply reward changes to a policy.

The selected training checkpoint is `policies/go2/trot/model_12596.pt`; its deployment model is `model_12596.ts` in the same directory. Use `evaluation/go2/teleop_locomotion.py` or `evaluation/go2/render_locomotion_demo.py` for evaluation, and `training/recipes/go2/export_trot_torchscript.py` for export.

Trot and pace stages share their gait's V1 play configuration. Bound play uses
the same forward commands, reward settings, and contacts as bound training.
Deployment command limits and physics reconciliation remain separate work.

Export utilities live in [training recipes](../../../training/recipes/go2); rendering and evaluation scripts live in [evaluation](../../../evaluation/go2). Run them as `./scripts/go2 train python <script> --help` from the monorepo root to see their preserved arguments. Frozen marking input is under `data/motions/go2/marking`, and selected model bundles are under `policies/go2`.

Shared serialization/configuration comes from `robot_types`; shared raw Go2 geometry comes from `go2_description`. Training contact and actuator overlays remain here. The [physics reconciliation backlog](../../../docs/cleanup-backlog.md) explains the remaining deployment differences.

## Reference actions

Marking and tap use the shared reference-tracking family. Authored references
and provenance live under `data/motions/go2/{marking,tap}`; tap's loop boundaries
are in `tap/tap.playback.json`. Task definitions hold the reward and training settings.

For cyclic tap training and evaluation:

```sh
./scripts/go2 train train Go2RLSkills-Go2-Tap-Cyclic-v1 --gpu-ids '[0]' --log-root outputs/training
./scripts/go2 train python evaluation/go2/evaluate_go2_marking.py --task tap-cyclic --cycles 10 \
  --checkpoint <run>/model_999.pt --agent-config <run>/params/agent.yaml \
  --output outputs/training/tap-evaluation.json --video outputs/training/tap.mp4
```

Use `Go2RLSkills-Go2-Tap-v1` and `--task tap` without `--cycles` for one-shot
training/evaluation. The evaluator uses saved policy timing; `--cycles` overrides
the count for cyclic actions. Inspect motion quality as well as completion.

Export with `training/recipes/go2/export_reference_policy.py --help`.
See the [reference-policy contract](../../../docs/contracts/reference-policy-v1.md#training-ownership)
for adding actions, and [runtime usage](../../../robots/go2/runtime/README.md#named-actions)
for deploying the selected bundles.
