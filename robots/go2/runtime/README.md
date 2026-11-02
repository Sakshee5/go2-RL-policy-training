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

## Selected policies

| Gait / action | Selection | Export |
| --- | --- | --- |
| Trot | `--gait robots/go2/configs/trot-v3.yaml` (default) | 12596 |
| Pace | `--gait robots/go2/configs/pace-v3.yaml` | 8997 |
| Bound | `--gait robots/go2/configs/bound-v1.yaml` | 22900 |
| Pronk | `--gait robots/go2/configs/pronk-v3.yaml` | 4995 |
| Marking | `--action marking` | One-shot reference action |
| Tap | `--action tap --action-cycles 3` | Cyclic reference action |

All four gait folders contain the selected `.pt` training checkpoint, `.ts`
(TorchScript) deployment model, and `.ts.meta.json` inference metadata. Trot and
pace retain their original bundle contents. Bound and pronk additionally include
`provenance.json` recording source identity, hashes, and validation limits.
A `.pt` training checkpoint is used for training/resuming/export, while the
controller loads the exported `.ts` actor.

Full configurations, reports, and old bundle notes remain in ignored local
`outputs/policy-artifacts/gaits/<gait>/` and original experiment folders.
Marking/tap additionally require their action metadata and reference trajectories.

Bound's earlier offline evidence covers forward 0.5–1.0 m/s with neutral posture.
Current deployment DDS trials are inconsistent: one fell, and an isolated repeat
completed marking but under-traveled. Resolve that before bound hardware trials.
Pronk passed short DDS hold/release and marking/one-tap return checks using synthetic
Pygame events. Neither policy is hardware-validated; see each provenance summary
for scope and local report locations.

Choose one gait and optionally
one action per controller run; there is no interactive policy selector. Standing
uses the selected gait at zero command, not a separate stand policy. An action
request follows gait → ramp to zero → settle → action → blend back to
zero-command gait. A settle timeout cancels the request. A compatible model
interface does not establish that every gait/action transition has been tested.

## Local simulation

`--gait PATH` selects a YAML with `model`, `observation_adapter`, `action_adapter`,
`command_limits`, and `phase_period_s`. Model paths resolve relative to that YAML.
Limits apply to fixed commands, keyboard, Joy-Con, and inference dry-run; phase
timing comes from the same config. The controller defaults to `robots/go2/configs/trot-v3.yaml`; inference dry-run requires an explicit `--gait` or `--checkpoint`. Both commands also accept a direct compatible TorchScript `--checkpoint`. That
option uses generic limits (vx −0.75–1.25 m/s, vy ±0.4 m/s, yaw ±0.75 rad/s,
pitch ±0.3 rad, roll ±0.2 rad, height ±0.06 m) and a 0.6 s phase period; it does
not discover gait capabilities from the model filename. Prefer `--gait` for
selected policies, especially bound.

The trot bundle uses the 50-input `go2_locomotion_v1` observation adapter and `go2_joint_position_v1` action adapter. Adapter versions describe the interface independently of the training stage.

Start the controller **first** in one terminal; it waits for simulator state:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --gait robots/go2/configs/trot-v3.yaml --action marking --teleop
```

Then start the simulator in another terminal:

```sh
./scripts/go2 deploy dog-training-mujoco-sim
```

## Keyboard control

`--teleop` (or `--teleop keyboard`) opens a Pygame control window. Focus that
window: **hold W to walk, release W to command zero**. All keyboard commands
start at zero, regardless of `--command`. Translation speed defaults to **0.5 m/s**
for every gait; use `--speed 0.25` to start lower. `+`/`=` and `-` adjust the preset
by 0.1 m/s per press, including while moving. The window shows the preset and
current six commands.

| Hold / press | Command |
| --- | --- |
| Hold W/S | Forward/back at the translation preset |
| Hold A/D | Strafe left/right at the preset, capped by the command limits |
| Hold Q/E | Turn at ±0.5 rad/s |
| Hold I/K, J/L | Pitch/roll at ±0.12 rad |
| Hold O/H | Height offset at ±0.03 m |
| Release command key | Neutralize that axis; opposing keys cancel |
| Space, X, or Z | Zero all commands; cancel a pending action or finish the current cyclic action cycle |
| B | Ramp all commands to zero; during cyclic playback, finish the current cycle |
| M | Request the selected action after ramping and settling |
| Esc / close window | Exit; hardware sends damping, not a standing hold |

Focus loss zeros commands. After a stop, focus loss, or action transition, release
held movement keys before pressing them again. Movement inputs during transitions
and playback are discarded; action requests do not queue. One-shot marking is
not interrupted by the stop keys once playback starts. Omit `--action` for gait-only
control.

This replaces the incremental terminal keyboard and separate `keyboard-hold`
mode; use `--teleop --speed 0.5` instead of `--teleop keyboard-hold --hold-speed 0.5`.
It requires a graphical desktop, not a plain SSH terminal. The window opens before
hardware takeover; confirm takeover in the terminal, then focus the window.
Releasing a key changes the target on the next controller cycle, not the robot's
physical velocity instantaneously.

The bound YAML clamps forward commands to 0–1.0 m/s and disables reverse,
lateral, yaw, and posture commands. Zero and intermediate speeds remain available
for stopping and transitions; **0.5–1.0 m/s is the evaluated moving range**, not
a guarantee for every command within the clamp. Trot, pace, and pronk retain their
previous deployment limits. Speed presets do not certify a policy for hardware.

For a locally paired right Joy-Con, use `--teleop joycon` instead. The stick controls forward/back and turning (Q/E) proportionally; hold the R bumper for strafing (A/D); the physical `Y` button requests the selected action and `X` stops until the stick is centered. The controller requires a device identified as `Joy-Con (R)` before hardware takeover, and neutralizes movement on disconnect until reconnection and recentering. Pygame reads the controller on the same host that runs the locomotion controller; this does not use the Go2 remote DDS topic. Pair the Joy-Con and verify the detected axes and printed X/Y/R button labels on the intended laptop first. Bluetooth availability, pairing, and input-device permissions on the robot host remain deployment prerequisites and must be checked there before onboard operation.

To observe inference without publishing commands, use the dry-run CLI while the simulator provides a DDS state stream:

```sh
./scripts/go2 deploy dog-training-locomotion-inference-dryrun --gait robots/go2/configs/trot-v3.yaml
```

## Adding a gait

For the existing 50-input locomotion interface, export the actor and metadata,
then add one YAML under `robots/go2/configs`. Copy a config such as
[pace-v3.yaml](../configs/pace-v3.yaml) and set the model path, trained phase
period, and deployment command limits. Each range must include zero; `[0, 0]`
disables an axis. The names are `vx`, `vy`, `yaw`, `pitch`, `roll`, and `height`
(in m/s, m/s, rad/s, rad, rad, and m respectively). An older three-field local
YAML must add these two capability fields explicitly.

No new controller or keyboard class is needed. A different observation/action
interface requires an explicit adapter; changing YAML cannot adapt model inputs.
For example, select pace and marking with:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --gait robots/go2/configs/pace-v3.yaml --action marking --teleop
```

For new actions, use the existing [reference-policy workflow](../../../docs/contracts/reference-policy-v1.md#adding-another-action):
a matching bundle and catalog entry reuse the action runtime and supervisor.

## Named actions

`--action NAME` selects `marking` or `tap` from `robots/go2/configs/actions.yaml`.
Both bundles are checked in under `policies/go2`. Use `--animation-bundle PATH`
or `--action-catalog PATH` for local experiments.

For three taps, start the controller below, then the simulator as described above:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --gait robots/go2/configs/trot-v3.yaml --action tap --action-cycles 3 --device cpu --teleop
```

Keyboard `M` or Joy-Con `Y` starts the selected action after ramping and settling.
Requests during playback do not queue. For cyclic actions, Space/`X`/`Z`/`B` finishes the
current cycle and authored return; `Ctrl+C` exits. `--action-cycles N` sets a
bounded count. Tap defaults to 10; see its [bundle notes](../../../policies/go2/tap-v1/README.md)
for validation limits. Marking is one-shot.

## Hardware

Replace `eth0` with the interface connected to the robot. First inspect the state stream:

```sh
./scripts/go2 deploy dog-training-lowstate-monitor --hardware --interface eth0
```

After the deployment simulation passes, place the robot on a clear level surface with its support/estop arrangement ready. Run the state monitor first and check a fresh stream with valid joints/IMU. For a single tap trial, run the controller against hardware without starting the local simulator:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --hardware --interface eth0 --gait robots/go2/configs/trot-v3.yaml --action tap --action-cycles 1 --teleop
```

Confirm takeover interactively, wait for stable standing, then press `M` once. Observe the complete return to standing before triggering again. Hardware transfer remains unvalidated; repeat the deployment simulation on the intended host before a hardware trial. Stop if balance or support-foot movement is unacceptable; `Ctrl+C` sends damping commands after takeover. Progress to repeated hardware taps only after a satisfactory single-tap trial.

For the existing marking action:

```sh
./scripts/go2 deploy dog-training-locomotion-controller --hardware --interface eth0 --gait robots/go2/configs/trot-v3.yaml --action marking --teleop
```

After receiving state, the controller prompts for takeover confirmation and releases sport mode. Use the keyboard control window after confirming takeover in the terminal. To use the Joy-Con, pair and verify it locally on the robot host before the run, then add `--teleop joycon`. `Ctrl+C` exits and sends damping commands after takeover (`kp=0`, default `kd=2`).

The locomotion controller accepts independent proportional and derivative gains for each motor. Add any combination of `--kp-{fl,fr,rl,rr}-{hip,thigh,calf}` and `--kd-{fl,fr,rl,rr}-{hip,thigh,calf}` with a nonnegative finite value. Omitted options retain the defaults below; these apply while walking and during action playback. `--damp-kd` remains the separate gain used for all actuators when exiting hardware control.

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
