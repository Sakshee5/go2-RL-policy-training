# Go2 runtime and local DDS simulation

This package retains the `dog_training_deploy` import and existing deployment CLIs. It owns state handling, posture inference/control, keyboard teleoperation, marking supervision, and the Unitree MuJoCo bridge.

From the monorepo root:

```sh
./scripts/bootstrap.sh deploy
./scripts/go2 deploy dog-training-posture-controller --help
```

Bootstrap runs `scripts/setup_cyclonedds.sh`, which builds the pinned CycloneDDS 0.10.2 used by the inherited hardware workflow. Bootstrap and launchers use that installation. A Linux GUI is required for interactive simulation and keyboard teleoperation.

For local DDS simulation, start this in one terminal:

```sh
./scripts/go2 deploy dog-training-mujoco-sim
```

In a second terminal, subscribe and compute posture actions:

```sh
./scripts/go2 deploy dog-training-posture-inference-dryrun --policy-config robots/go2/configs/posture-v5.yaml
```

The dry run consumes the live DDS state stream; it is not an offline model smoke test. It does not publish commands. For interactive closed-loop simulation:

```sh
./scripts/go2 deploy dog-training-posture-controller --policy-config robots/go2/configs/posture-v5.yaml --teleop
```

Use `--animation-bundle policies/go2/marking-v1` with the controller to enable the supported marking example. The animation supervisor accepts the existing specific bundle contract; arbitrary animator clips require the [planned generalization](../../../docs/cleanup-backlog.md).

| CLI | Purpose |
| --- | --- |
| `dog-training-mujoco-sim` | Local Unitree MuJoCo and DDS bridge |
| `dog-training-lowstate-monitor` | Joint and IMU state summaries |
| `dog-training-posture-inference-dryrun` | Subscribe to state and compute actions without publishing |
| `dog-training-posture-controller` | Closed-loop posture control and optional marking supervision |

Teleoperation: `W/S` forward velocity, `A/D` lateral velocity, `Q/E` yaw, `I/K` pitch, `J/L` roll, `O/H` height, `X` stop velocity/yaw, `Z` zero all. See CLI help for hardware/interface selection and other controls. These quickstarts use the local simulator defaults; the migration itself does not add hardware validation.

Run package checks with `./scripts/go2 deploy python -m pytest robots/go2/runtime/tests`. Robot configuration and model artifacts are owned by sibling/root directories rather than embedded in the Python source. Runtime V6 support was omitted from this first pass.

Device selection: controller and inference dry-run already prefer `cuda:0` when `torch.cuda.is_available()` is true and otherwise use CPU. Omit `--device` for this behavior. Use `--device cuda:0` to require GPU or `--device cpu` to force CPU. This selects policy inference; the interactive native MuJoCo simulation and animator IK remain CPU computations.
