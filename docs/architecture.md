# Architecture and ownership

The repository groups code by the part of the robotics pipeline it owns. It currently supports Go2, while leaving room for additional robot descriptions, simulator integrations, and runtime packages without introducing a new multi-robot framework.

## Pipeline

```mermaid
flowchart LR
    A[Animator: editable motion JSON] --> B[Dense reference NPZ]
    B --> C[MJLab task and policy training]
    C --> D[Policy export and evaluation]
    D --> E[Go2 runtime: inference and DDS control]
    F[Shared contracts] --> A
    F --> C
    F --> E
    G[Go2 description] --> A
    G --> C
```

Locomotion and stand tasks start directly with task configuration; animation references are optional inputs to the broader pipeline. The marking policy learns residual joint corrections around a reference trajectory. Its runtime combines posture control, marking inference, and transition supervision.

## Dependency boundaries

| Distribution / import | Owner | Consumers |
| --- | --- | --- |
| `robot-contracts` / `robot_contracts` | `common/contracts` | Animator, training, runtime |
| `go2-description` / `go2_description` | `robots/go2/description` | Animator, training, runtime |
| `go2-rl-skills-v1` / `go2_rl_skills_v1` | `simulation/go2/mjlab` | Training, export, evaluation |
| `dog-training-deploy` / `dog_training_deploy` | `robots/go2/runtime` | DDS simulation and robot control |
| `robot-animator` / `robot_animator` | `tools/robot_animator` | Motion editing and export |

The two shared packages use editable local path dependencies. Application facades retain old import locations while sharing implementation. Motion/reference and policy configuration schemas belong in `robot_contracts`; neural inference and robot control remain with their current application owners. The shared raw XML and meshes have one owner in `go2_description`; simulator-specific overlays stay with the simulator. Sharing assets does not assert identical compiled physics.

`training/recipes/go2` and `evaluation/go2` contain workflow scripts run in the training environment. They are organizational directories, not additional distributions. Runtime's Unitree MuJoCo adapter remains in its current Python package because moving it independently would add import churn. Containers have a reserved location but are not implemented in this pass.

## Environments

Animator, training, and deployment each keep a `pyproject.toml`, `uv.lock`, and local `.venv`. Root shell launchers select the appropriate project and run from the repository root. There is no repository-wide lockfile or implicit root environment. The artifacts launcher uses a fourth, small utility environment for the standalone bundle transfer scripts.

The separation preserves existing dependency requirements and avoids coupling a browser tool to a training GPU stack or native DDS setup. It is not a conclusion that three MuJoCo versions are intrinsically necessary. A measured consolidation experiment is in the backlog; independent environments remain useful even if versions converge.

Only third-party projects use submodules: MJLab, the Unitree Python SDK, and Unitree MuJoCo. Native CycloneDDS uses the pinned source build recipe. First-party source is integrated directly.

## Data and model boundaries

Editable motion JSON and dense NPZ are distinct formats. Their shared loaders preserve existing semantics; consumers retain task-specific validation. See [motion contract](contracts/motion-v1.md) and [marking contract](contracts/marking-v1.md).

V5 posture and marking have different observation/action contracts and exporters. A policy bundle describes its adapter; it is not interchangeable with another policy merely because both control Go2. The marking bundle carries model, configuration, metadata, reference, and provenance. Its current loader deliberately restricts the supported clip.

Selected artifacts live in `policies/go2/`; frozen reference data lives in `data/motions/go2/`. Checkout-oriented workflows discover the repository through its marker or `GO2_REPO_ROOT`; explicit artifact paths remain appropriate for external deployments. Packaged robot geometry is independent of the caller's working directory.

Source revisions and hashes are recorded in the [inspection inventory](source-inventory.json). The [asset provenance note](migration/go2-asset-provenance.md) records the raw model origin. Historical evaluation evidence is retained under `docs/archive/marking` and must not be presented as a fresh monorepo test result.
