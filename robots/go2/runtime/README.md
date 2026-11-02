# Go2 runtime and local DDS simulation

This package exposes the `dog_training_deploy` import and deployment CLIs. It owns state handling, locomotion inference/control, keyboard and Joy-Con teleoperation, named reference-action supervision, and the Unitree MuJoCo bridge.

On Ubuntu/Debian, install the native build prerequisites once per machine:

```sh
sudo apt install build-essential pkg-config libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev libsdl2-ttf-dev libfreetype6-dev libportmidi-dev
```

From the monorepo root:

```sh
./scripts/bootstrap.sh deploy
./scripts/go2 deploy dog-training-locomotion-controller --help
```

Bootstrap runs `scripts/setup_cyclonedds.sh`, which builds the pinned CycloneDDS 0.10.2 used by the hardware workflow. Bootstrap and launchers use that installation. A Linux GUI is required for interactive simulation and keyboard teleoperation.

The runtime uv configuration builds pygame from source against system SDL. This avoids the bundled SDL 2.28.4 wheel's fallback joystick detection, which can miss a right Joy-Con even when Linux receives its stick and button events. Bootstrap checks the SDL build prerequisites before setting up deployment. Other Linux distributions need equivalent development packages and a system SDL build with udev support.

If this deployment venv already contains pygame from a prebuilt wheel, rebuild it once:

```sh
uv sync --locked --project robots/go2/runtime --python 3.12 --reinstall-package pygame
```

The deployment venv is `robots/go2/runtime/.venv`; `./scripts/go2 deploy ...` selects it automatically. After pairing the Joy-Con, verify pygame detection without starting the robot controller:

```sh
./scripts/go2 deploy python -c 'import pygame; pygame.joystick.init(); print("SDL:", pygame.get_sdl_version()); print([pygame.joystick.Joystick(i).get_name() for i in range(pygame.joystick.get_count())])'
```

## Local simulation

`--gait PATH` selects a YAML file containing exactly `model`, `observation_adapter`, and `action_adapter`. Model paths resolve relative to that YAML. The controller defaults to `robots/go2/configs/trot-v3.yaml`; inference dry-run requires an explicit `--gait` or `--checkpoint`. Both commands accept a direct compatible TorchScript `--checkpoint` as an alternative to `--gait`.

The trot bundle uses the 50-input `go2_locomotion_v1` observation adapter and `go2_joint_position_v1` action adapter. Adapter versions describe the interface independently of the training stage.

Start the controller **first** in one terminal; it waits for simulator state:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --gait robots/go2/configs/trot-v3.yaml --animation-bundle policies/go2/marking-v1 --teleop
```

Then start the simulator in another terminal:

```sh
./scripts/go2 deploy dog-training-mujoco-sim
```

Keep keyboard focus in the controller terminal for keyboard teleoperation. Commands are incremental: each keypress changes the stored target, and releasing a key does not zero it. `W/S` changes forward velocity, `A/D` lateral velocity, `Q/E` yaw, `I/K` pitch, `J/L` roll, and `O/H` height. `X` stops velocity/yaw; `Z` zeros all commands and cancels marking before playback begins. `B` ramps all commands to zero; `M` requests marking, including ramp-to-zero and settling. Marking requests are accepted while walking; movement inputs during the transition/playback are discarded. Omit `--animation-bundle` for locomotion-only control.

For a locally paired right Joy-Con, use `--teleop joycon` instead. The stick controls forward/back and turning (Q/E) proportionally; hold the R bumper for strafing (A/D); the physical `Y` button requests marking and `X` stops until the stick is centered. The controller requires a device identified as `Joy-Con (R)` before hardware takeover, and neutralizes movement on disconnect until reconnection and recentering. Pygame reads the controller on the same host that runs the locomotion controller; this does not use the Go2 remote DDS topic. Pair the Joy-Con and verify the detected axes and printed X/Y/R button labels on the intended laptop first. Bluetooth availability, pairing, and input-device permissions on the robot host remain deployment prerequisites and must be checked there before onboard operation.

To observe inference without publishing commands, use the dry-run CLI while the simulator provides a DDS state stream:

```sh
./scripts/go2 deploy dog-training-locomotion-inference-dryrun --gait robots/go2/configs/trot-v3.yaml
```

## Named actions and tap

The controller selects a trained action with `--action NAME`; keyboard `M` or Joy-Con `Y` triggers the selected action after ramping to neutral and checking fresh, settled state. Names and bundle paths come from `robots/go2/configs/actions.yaml`. The tap entries currently select local experimental exports under ignored `outputs/`; a fresh checkout needs those bundles exported or a custom catalog. Training references themselves are checked in under `data/motions/go2/tap`. Paths are relative to that catalog. A future policy with the supported reference-correction ABI needs a bundle and one catalog entry; action-specific controller code is unnecessary. Use `--action-catalog PATH` for a different catalog or `--animation-bundle PATH` for a direct bundle. The selected marking bundle now uses the same named-action contract; its model and reference are unchanged. Old marking-only adapter identifiers are rejected.

The initial tap candidate is at `outputs/training/go2_tap/deploy`. To test it in the deployment simulator, start this controller first, then run `dog-training-mujoco-sim` in another terminal as above:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --gait robots/go2/configs/trot-v3.yaml --action tap --teleop
```

Press `M` once after the robot is standing steadily; expect `RAMP_TO_ZERO`, `SETTLE`, `ANIMATE`, `RETURN`, then `WALK`. Verify the front-right paw lifts, the support feet stay planted, the body remains stable, and the robot returns to standing before trying hardware. The initial candidate plays one 2.65-second episode; repeated keypresses during playback do not queue actions.

A cyclic reference repeats lift → touch down → grounded pause while preserving the simulated robot state and policy history between cycles. Entry and exit holds occur once around the sequence. A policy trained for cyclic playback declares its timing and default cycle count in `metadata.json`. `--action-cycles 1` bounds the first trial to one cycle; `--action-cycles 3` requests three. Repetition is rejected for one-shot bundles. During cyclic playback, keyboard `Z` or `B` requests a stop after the current cycle and final standing hold. `Ctrl+C` remains the controller exit. Only use a cyclic candidate after its repeated-cycle evaluation succeeds.

The cyclic anti-slip candidate `tap-antislip` selects exactly `model_1899.pt` from run `2026-10-28_16-50-00_stable-cyclic-antislip-seed76`, exported under `outputs/training/go2_tap_cyclic/deploy-antislip-seed76`. It is a separate experimental action; `tap` still selects the original single-shot policy. Its trained default is six cycles (11.45 seconds), and one cycle including entry/exit holds takes 2.95 seconds. For the first deployment-simulator trial, start the controller below, then `./scripts/go2 deploy dog-training-mujoco-sim` in another terminal:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --action tap-antislip --action-cycles 1 --teleop
```

For a hardware trial after checking the deployment simulation on the intended host, first run the lowstate monitor as below, then use the robot Ethernet interface in this command:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --hardware --interface eth0 --action tap-antislip --action-cycles 1 --teleop
```

Confirm takeover, wait for steady standing, and press `M` once. Keep a support/estop arrangement ready. After a satisfactory single-cycle hardware trial, `--action-cycles 3` requests three taps; keep an explicit bound because omitting the option requests all six trained cycles. `Z` or `B` finishes the current cycle and exits through the standing hold; `Ctrl+C` exits into damping, which can let an unsupported robot collapse. This candidate passed one nominal headless Unitree DDS/controller trial with one cycle and one with six cycles, including settle/playback/return, without a fall. Reports, traces, and `deployment-six-taps.mp4` are saved alongside the bundle. These are deployment-simulator checks; this candidate still has measurable foot/body drift in training evaluation and has not been tested on real hardware.

Named reference bundles use `go2_reference_v1` with `go2_reference_correction_v1` (0.25 rad) or `go2_reference_correction_v2` (explicitly 0.35 or 0.40 rad) in `policy.yaml` with `model.ts`, `metadata.json`, `reference.npz`, and `provenance.json`. The loader validates timing, dimensions, joint/foot ordering, standing endpoints, supported gains/limits, and source/model hashes before DDS starts. The manifest specifies the action name and `once`/`cyclic` playback mode; simulator and runtime share the playback clock. An animation NPZ alone is insufficient: its matching trained model and metadata are required.

## CPU-trained ten-tap candidate

`tap-ten` selects checkpoint `model_2200.pt` from
`2026-10-31_18-36-50_tap-range040-robust-cpu-seed79`, packaged at
`outputs/training/go2_tap_cyclic/deploy-ten-cpu-seed79`. Its matching reference
shifts weight once, repeats a 0.8-second tap, and returns once. The default is
10 taps (10.35 seconds); training varied the count from 3 to 10. The explicitly
declared v2 action adapter uses a 0.40-radian correction scale with unchanged
joint limits, PD gains and actuator effort limits.

In isolated Unitree deployment simulation, five ten-tap starts completed with
no falls/body contacts: maximum support movement was 4.0 mm during tapping and
10.3 mm including the return, with 3.43–3.92 cm tap peaks and under 2.9 degrees
tilt. One-tap playback and stopping after three taps also passed. All 79 native
training-scene sensitivity episodes completed, but that separate model still
showed up to 4.41 cm support drift and up to 6.06 cm lift with 40 ms added action
delay. The strict 2 cm native stationary-support screening target is therefore
not met. These are simulation results, not proof of real-robot stability.
Reports and the recorded deployment video are in the bundle's `evaluation/`.

For deployment simulation, use this controller and start the simulator in the
second terminal as described above:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --gait robots/go2/configs/trot-v3.yaml --action tap-ten --action-cycles 10 --device cpu --teleop
```

`M` starts the selected count; `Z`/`B` finishes the current tap and the authored
return. There is no unbounded tapping mode. Counts beyond 10 are unvalidated.
For an initial supported hardware validation, follow the state-stream/takeover
steps below and explicitly start with one tap:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --hardware --interface eth0 --gait robots/go2/configs/trot-v3.yaml --action tap-ten --action-cycles 1 --device cpu --teleop
```

Replace `eth0` with the robot interface. A satisfactory single-tap hardware
trial is required before progressing to 3 and 10 taps. Hardware behavior has
not been tested by this training/evaluation session. The existing `tap` and
`tap-antislip` catalog entries still select their earlier bundles.

## Hardware

Replace `eth0` with the interface connected to the robot. First inspect the state stream:

```sh
./scripts/go2 deploy dog-training-lowstate-monitor --hardware --interface eth0
```

After the deployment simulation passes, place the robot on a clear level surface with its support/estop arrangement ready. Run the state monitor first and check a fresh stream with valid joints/IMU. For a single tap trial, run the controller against hardware without starting the local simulator:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --hardware --interface eth0 --gait robots/go2/configs/trot-v3.yaml --action tap --action-cycles 1 --teleop
```

Confirm takeover interactively, wait for stable standing, then press `M` once. Observe the complete return to standing before triggering again. The current one-shot tap passed a headless loopback DDS/controller smoke test using the pinned Unitree simulator model, including the complete settle/playback/return sequence. Hardware transfer remains unvalidated; repeat the deployment simulation on the intended host before a hardware trial. Stop if balance or support-foot movement is unacceptable; `Ctrl+C` sends damping commands after takeover. Do not enable repeated tapping until the cyclic candidate passes simulation and a single hardware cycle.

For the existing marking action:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --hardware --interface eth0 --gait robots/go2/configs/trot-v3.yaml --animation-bundle policies/go2/marking-v1 --teleop
```

After receiving state, the controller prompts for takeover confirmation and releases sport mode. For keyboard mode, keep focus in its terminal. To use the Joy-Con, pair and verify it locally on the robot host before the run, then add `--teleop joycon`. `Ctrl+C` exits and sends damping commands after takeover (`kp=0`, default `kd=2`).

The locomotion controller accepts independent proportional and derivative gains for each motor. Add any combination of `--kp-{fl,fr,rl,rr}-{hip,thigh,calf}` and `--kd-{fl,fr,rl,rr}-{hip,thigh,calf}` with a nonnegative finite value. Omitted options retain the defaults below; these apply while walking and during marking playback. `--damp-kd` remains the separate gain used for all actuators when exiting hardware control.

| Joint | kp option (default) | kd option (default) |
| --- | --- | --- |
| FL hip | `--kp-fl-hip` (20) | `--kd-fl-hip` (1) |
| FL thigh | `--kp-fl-thigh` (20) | `--kd-fl-thigh` (1) |
| FL calf | `--kp-fl-calf` (40) | `--kd-fl-calf` (2) |
| FR hip | `--kp-fr-hip` (20) | `--kd-fr-hip` (1) |
| FR thigh | `--kp-fr-thigh` (20) | `--kd-fr-thigh` (1) |
| FR calf | `--kp-fr-calf` (40) | `--kd-fr-calf` (2) |
| RL hip | `--kp-rl-hip` (20) | `--kd-rl-hip` (1) |
| RL thigh | `--kp-rl-thigh` (20) | `--kd-rl-thigh` (1) |
| RL calf | `--kp-rl-calf` (40) | `--kd-rl-calf` (2) |
| RR hip | `--kp-rr-hip` (20) | `--kd-rr-hip` (1) |
| RR thigh | `--kp-rr-thigh` (20) | `--kd-rr-thigh` (1) |
| RR calf | `--kp-rr-calf` (40) | `--kd-rr-calf` (2) |

## Commands and development

| CLI | Purpose |
| --- | --- |
| `dog-training-mujoco-sim` | Local Unitree MuJoCo and DDS bridge |
| `dog-training-lowstate-monitor` | Joint and IMU state summaries |
| `dog-training-locomotion-inference-dryrun` | Subscribe to state and compute actions without publishing |
| `dog-training-locomotion-controller` | Closed-loop locomotion control and optional named action supervision |

Run package checks with `./scripts/go2 deploy python -m pytest robots/go2/runtime/tests`. Robot configuration and model artifacts are owned by sibling/root directories rather than embedded in the Python source.

Device selection: controller and inference dry-run already prefer `cuda:0` when `torch.cuda.is_available()` is true and otherwise use CPU. Omit `--device` for this behavior. Use `--device cuda:0` to require GPU or `--device cpu` to force CPU. This selects policy inference; the interactive native MuJoCo simulation and animator IK remain CPU computations.
