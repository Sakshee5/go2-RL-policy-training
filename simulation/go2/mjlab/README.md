# Go2 training with MJLab

This package owns the migrated Go2 MJLab tasks and training integration. Its Python import remains `go2_rl_skills_v1` and its MJLab task discovery entry point remains registered.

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
| `Go2RLSkills-Go2-Flat-v1` | Baseline flat locomotion |
| `Go2RLSkills-Go2-Stand-FromScratch-v1` | Stand training example |
| `Go2RLSkills-Go2-Posture-Flat` | Posture/locomotion |
| `Go2RLSkills-Go2-Posture-Speed-v5` | V5 posture/locomotion |
| `Go2RLSkills-Go2-Marking-v1` | Nominal marking reference tracking |
| `Go2RLSkills-Go2-Marking-v1-Robust` | Robust marking variant |

V4 configuration helpers remain because V5 uses them; V4 is not a public registered task. V6, ball, and rough-terrain experiments remain in the old repositories.

Export and pretraining utilities live in [training recipes](../../../training/recipes/go2); rendering and evaluation scripts live in [evaluation](../../../evaluation/go2). Run them as `./scripts/go2 train python <script> --help` from the monorepo root to see their preserved arguments. Frozen marking input is under `data/motions/go2/marking`, and selected model bundles are under `policies/go2`.

Shared serialization/configuration comes from `robot_contracts`; shared raw Go2 geometry comes from `go2_description`. Training contact and actuator overlays remain here. The [physics reconciliation backlog](../../../docs/cleanup-backlog.md) explains the remaining deployment differences.
