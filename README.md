# Go2 training monorepo

An integrated checkout for Go2 motion authoring, simulation and training, policy export, evaluation, and deployment. First-party code is maintained here; pinned upstream dependencies live in `third_party/`.

This first pass keeps the existing Python imports, policy contracts, and simulator behavior while consolidating shared motion serialization, policy configuration, and robot assets. It includes baseline locomotion, stand-from-scratch, posture/V5, the marking demo, and the animator. V6, ball, and rough-terrain experiments remain in the original repositories.

## Start here

Use Linux and Python 3.12 with uv. Run the following from this repository's root. Each application has its own locked environment; there is intentionally no root `pyproject.toml`.

```sh
git submodule update --init --recursive
./scripts/bootstrap.sh animate
./scripts/go2 animate robot-animator tools/robot_animator/examples/territory_marking.json
```

Open the URL printed by the animator. For a headless JSON-to-NPZ export:

```sh
mkdir -p outputs
./scripts/go2 animate robot-animator-export tools/robot_animator/examples/territory_marking.json outputs/territory_marking.npz
```

Install training dependencies with `./scripts/bootstrap.sh train`. The default is the CUDA 12.8 environment (`.venv-cu128`); training uses GPU 0 when CUDA is available and falls back to CPU otherwise. For the smaller CPU-only installation, use `GO2_TRAIN_EXTRA=cpu` for both bootstrap and launcher. See [training](simulation/go2/mjlab/README.md) for task discovery and workflow locations.

Deployment needs the pinned native CycloneDDS installation as well as Python dependencies. Start with [runtime setup and simulation](robots/go2/runtime/README.md). `./scripts/bootstrap.sh all` installs all three application environments and the small artifact-transfer environment.

## Find the code

| Location | Responsibility |
| --- | --- |
| `common/contracts/` | Shared motion, reference, serialization, and policy configuration contracts |
| `robots/go2/description/` | Shared raw Go2 XML, meshes, and joint identity |
| `simulation/go2/mjlab/` | MJLab environments, tasks, training integrations, and tests |
| `training/recipes/go2/` | Policy exporters and marking pretraining checks |
| `evaluation/go2/` | Evaluation, rendering, and teleoperation scripts |
| `tools/robot_animator/` | Pose authoring, trajectory generation, JSON/NPZ export |
| `tools/policy_artifacts/` | One copy of the policy bundle download/upload utilities |
| `robots/go2/runtime/` | DDS state handling, inference, teleoperation, and local simulator bridge |
| `robots/go2/configs/` | Robot deployment configuration |
| `robots/go2/deployments/` | Reserved for future deployment/container definitions |
| `data/motions/go2/marking/` | Frozen marking reference and provenance |
| `policies/go2/` | Selected posture and marking model artifacts |
| `third_party/` | Pinned source dependencies |

Directory names describe ownership; they do not prescribe Python module names. The existing imports `go2_rl_skills_v1`, `dog_training_deploy`, and `robot_animator` remain valid. Shared distributions expose `robot_contracts` and `go2_description`.

Read [architecture](docs/architecture.md), [decisions](docs/decisions.md), and the [cleanup backlog](docs/cleanup-backlog.md) before extending the layout. The [initial proposal](docs/monorepo-proposal.md) and [source inventory](docs/source-inventory.json) describe the inspection baseline; the decisions document supersedes their original recommendations about retaining all experiments. Archived marking evidence documents earlier source-worktree runs, not fresh validation of this checkout.

The [first-pass validation report](docs/validation/first-pass.md) records the checks run on this checkout and suggested review steps. One inherited bug was corrected: quaternion-to-gravity conversion in deployment. Simulation and numerical checks pass; the changed observation calculation needs hardware revalidation before treating this as the previously tested robot baseline.

Training and deployment still have different physics configurations. The marking runtime also accepts the specific supported marking bundle, not arbitrary animator exports. Both are explicit follow-up work; see the backlog. This migration does not establish new hardware validation.
