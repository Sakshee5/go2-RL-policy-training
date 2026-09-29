# Go2 runtime and local DDS simulation

This package retains the `dog_training_deploy` import and existing deployment CLIs. It owns state handling, posture inference/control, keyboard teleoperation, marking supervision, and the Unitree MuJoCo bridge.

From the monorepo root:

```sh
./scripts/bootstrap.sh deploy
./scripts/go2 deploy dog-training-posture-controller --help
```

Bootstrap runs `scripts/setup_cyclonedds.sh`, which builds the pinned CycloneDDS 0.10.2 used by the hardware workflow. Bootstrap and launchers use that installation. A Linux GUI is required for interactive simulation and keyboard teleoperation.

## Local simulation

Start the controller **first** in one terminal; it waits for simulator state:

```sh
./scripts/go2 deploy dog-training-posture-controller --policy-config robots/go2/configs/posture-v5.yaml --animation-bundle policies/go2/marking-v1 --teleop
```

Then start the simulator in another terminal:

```sh
./scripts/go2 deploy dog-training-mujoco-sim
```

Keep keyboard focus in the controller terminal for teleoperation. Commands are incremental: each keypress changes the stored target, and releasing a key does not zero it. `W/S` changes forward velocity, `A/D` lateral velocity, `Q/E` yaw, `I/K` pitch, `J/L` roll, and `O/H` height. `X` stops velocity/yaw; `Z` zeros all commands and cancels marking before playback begins. `B` ramps all commands to zero; `M` requests marking, including ramp-to-zero and settling. Marking requests are accepted while walking; movement inputs during the transition/playback are discarded. Omit `--animation-bundle` for posture-only control.

To observe inference without publishing commands, use the dry-run CLI while the simulator provides a DDS state stream:

```sh
./scripts/go2 deploy dog-training-posture-inference-dryrun --policy-config robots/go2/configs/posture-v5.yaml
```

The marking loader accepts the supported bundle; arbitrary animator clips require [generic playback work](../../../docs/cleanup-backlog.md).

## Hardware

Replace `eth0` with the interface connected to the robot. First inspect the state stream:

```sh
./scripts/go2 deploy dog-training-lowstate-monitor --hardware --interface eth0
```

Then run the controller against hardware, without starting the local simulator:

```sh
./scripts/go2 deploy dog-training-posture-controller --hardware --interface eth0 --policy-config robots/go2/configs/posture-v5.yaml --animation-bundle policies/go2/marking-v1 --teleop
```

After receiving state, the controller prompts for takeover confirmation and releases sport mode. Keep focus in its terminal for the same teleoperation keys. `Ctrl+C` exits and sends damping commands after takeover (`kp=0`, default `kd=2`).

## Commands and development

| CLI | Purpose |
| --- | --- |
| `dog-training-mujoco-sim` | Local Unitree MuJoCo and DDS bridge |
| `dog-training-lowstate-monitor` | Joint and IMU state summaries |
| `dog-training-posture-inference-dryrun` | Subscribe to state and compute actions without publishing |
| `dog-training-posture-controller` | Closed-loop posture control and optional marking supervision |

Run package checks with `./scripts/go2 deploy python -m pytest robots/go2/runtime/tests`. Robot configuration and model artifacts are owned by sibling/root directories rather than embedded in the Python source.

Device selection: controller and inference dry-run already prefer `cuda:0` when `torch.cuda.is_available()` is true and otherwise use CPU. Omit `--device` for this behavior. Use `--device cuda:0` to require GPU or `--device cpu` to force CPU. This selects policy inference; the interactive native MuJoCo simulation and animator IK remain CPU computations.
