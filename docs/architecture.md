# Architecture

Directories group code by pipeline responsibility; Python packages have their own names and dependency boundaries.

| Owner | Python import | Responsibility |
| --- | --- | --- |
| `common/types` | `robot_types` | Motion/reference types, serialization, policy configuration |
| `robots/go2/description` | `go2_description` | Raw XML/meshes, joint identity and motor mapping |
| `simulation/go2/mjlab` | `go2_rl_skills_v1` | Environments, tasks, training integration |
| `robots/go2/runtime` | `dog_training_deploy` | DDS, inference/control, teleoperation, simulator bridge |
| `tools/robot_animator` | `robot_animator` | Pose editing, kinematic trajectories, export |

Animator JSON becomes a dense reference NPZ. A marking training task learns joint corrections around that reference; export produces a model bundle for runtime inference and transition supervision. Locomotion and stand tasks start directly from task configuration without animator data. See [motion format](contracts/motion-v1.md) and [marking policy contract](contracts/marking-v1.md).

Applications depend on `robot-types` and `go2-description` through editable local paths. Shared packages own data semantics and robot identity; training, neural inference, and simulator behavior stay in the application owners. Existing application import facades delegate shared IO to `robot_types`.

Training, runtime, and animator have separate uv manifests, lockfiles, and environments. Artifact transfer has a small fourth environment. Root launchers select the project and run from the repository root. There is no root uv workspace. Separate environments isolate GPU, native DDS, and editor requirements; they do not preclude future MuJoCo version alignment.

`training/recipes/go2` contains exporters; `evaluation/go2` contains evaluation and rendering scripts. Both run in the training environment. `data/motions/go2` stores authored references; `policies/go2` stores selected model bundles with the metadata required by their loaders. Checkout data discovery uses `.go2-monorepo` or `GO2_REPO_ROOT`; geometry is packaged with `go2_description`.

Only upstream dependencies use submodules: MJLab, Unitree Python SDK, and Unitree MuJoCo. Native CycloneDDS uses a pinned source build recipe. First-party code is integrated directly.

Sharing raw geometry does not imply identical compiled simulator physics. Training overlays and the Unitree simulator model currently differ; [baseline reconciliation](cleanup-backlog.md) is planned. Marking's loader also enforces a specific supported clip; broader playback needs a compatible reference/policy contract.
