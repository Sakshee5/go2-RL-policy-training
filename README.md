# Go2 training monorepo

An integrated checkout for Go2 motion authoring, simulation and training, policy export, evaluation, and deployment. First-party code is maintained here; pinned upstream dependencies live in `third_party/`.

Includes trot, pace, bound, and pronk locomotion, a separate baseline, stand-from-scratch, marking, cyclic tap, and the animator. Shared packages provide motion serialization, policy configuration, and robot assets.

## Trained policies

These six Go2 policies run in MuJoCo. Select a preview to watch the full rollout, or select a policy name to open its model bundle.

| [Trot](policies/go2/trot/) | [Pace](policies/go2/pace/) |
| --- | --- |
| [![Trot rollout](docs/videos/trot.webp)](docs/videos/trot.mp4) | [![Pace rollout](docs/videos/pace.webp)](docs/videos/pace.mp4) |
| Diagonal leg pairs step together. | The two legs on each side step together. |

| [Bound](policies/go2/bound/) | [Pronk](policies/go2/pronk/) |
| --- | --- |
| [![Bound rollout](docs/videos/bound.webp)](docs/videos/bound.mp4) | [![Pronk rollout](docs/videos/pronk.webp)](docs/videos/pronk.mp4) |
| The front pair and rear pair take turns pushing off. | All four legs push off together. |

| [Marking](policies/go2/marking-v1/) | [Cyclic tap](policies/go2/tap-v1/) |
| --- | --- |
| [![Marking rollout](docs/videos/marking.webp)](docs/videos/marking.mp4) | [![Cyclic tap rollout](docs/videos/tap.webp)](docs/videos/tap.mp4) |
| The Go2 lifts its left hind leg, holds it, then returns to stance. | The Go2 taps three times with its right front foot, then returns to stance. |

For gait selection, action playback, and validation notes, see the [runtime guide](robots/go2/runtime/README.md#selected-policies).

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
| `common/types/` | Shared motion, reference, serialization, and policy configuration contracts |
| `robots/go2/description/` | Shared raw Go2 XML, meshes, and joint identity |
| `simulation/go2/mjlab/` | MJLab environments, tasks, training integrations, and tests |
| `training/recipes/go2/` | Policy exporters |
| `evaluation/go2/` | Evaluation, rendering, and teleoperation scripts |
| `tools/robot_animator/` | Pose authoring, trajectory generation, JSON/NPZ export |
| `tools/policy_artifacts/` | One copy of the policy bundle download/upload utilities |
| `robots/go2/runtime/` | DDS state handling, inference, teleoperation, and local simulator bridge |
| `robots/go2/configs/` | Robot deployment configuration |
| `robots/go2/deployments/` | Reserved for future deployment/container definitions |
| `data/motions/go2/` | Frozen marking/tap references and provenance |
| `policies/go2/` | Selected locomotion, marking, and tap model bundles |
| `third_party/` | Pinned source dependencies |

Directory names describe ownership; they do not prescribe Python module names. The existing imports `go2_rl_skills_v1`, `dog_training_deploy`, and `robot_animator` remain valid. Shared distributions expose `robot_types` and `go2_description`.

See [architecture](docs/architecture.md) for package boundaries, [integration checks](tests/integration/README.md) for pipeline testing, and the [cleanup backlog](docs/cleanup-backlog.md) for open design work.
