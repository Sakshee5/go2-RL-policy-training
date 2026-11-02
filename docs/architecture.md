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

Sharing raw geometry does not imply identical compiled simulator physics. Training overlays and the Unitree simulator model currently differ; [baseline reconciliation](cleanup-backlog.md) is planned. Marking and tap use the shared [reference-policy contract](contracts/reference-policy-v1.md), a deployment catalog and data-driven timing. Training and runtime share the playback clock; neural inference stays in its application owner.

Reference actions share `task_families/reference_tracking` inside the training
owner. Marking and tap supply separate reward profiles to its neutral scene
builder; neither derives its environment from the other. Registration and
evaluation resolve `tasks/go2/reference_actions.py`. Shared playback timing comes
directly from `robot_types`; no marking compatibility facade remains. Frozen
references live under `data/motions/go2/<action>` so discovery does not require
personal run outputs. See [adding an action](contracts/reference-policy-v1.md#training-ownership).

Deployment gait YAMLs own command limits and phase timing alongside their model
and adapter selection. The shared `robot_types.policy` loader validates these
fields; both deployment CLIs consume them. Gaits with the same interface reuse
the observation builder, action adapter, and teleop sources. See
[adding a gait](../robots/go2/runtime/README.md#adding-a-gait).

Within runtime, `go2/state_buffer.py` owns the raw DDS sample handoff shared by
the controller and inference dry-run; `go2/state_stream.py` owns control timing.
Keyboard and Joy-Con sources emit `cli/command_event.py` events; the existing
action supervisor owns transition acceptance. Input sources handle physical
key/button edges, while the supervisor guards requests across control epochs.
