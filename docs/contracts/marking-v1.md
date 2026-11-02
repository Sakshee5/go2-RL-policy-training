# Marking policy contract v1

Tasks `Go2RLSkills-Go2-Marking-v1` and `Go2RLSkills-Go2-Marking-v1-Robust` train residual joint corrections around `data/motions/go2/marking/leg-lift-mark.npz`. Its [motion format](motion-v1.md) defines name ordering, WXYZ orientations, timestamps, and contact/pin semantics. Joint order is FL, FR, RL, RR, each hip/thigh/calf; Unitree motor indices are `(3,4,5,0,1,2,9,10,11,6,7,8)`.

## Observation and action

The actor consumes 56 float32 values, without history or observation normalization:

| Values | Count | Scale |
| --- | --- | --- |
| Body gyro | 3 | 1 |
| Body-frame projected gravity | 3 | 1 |
| Joint position minus reference | 12 | 1 |
| Joint velocity | 12 | 0.05 |
| Previous clipped normalized correction | 12 | 1 |
| `sin(2π phase)`, `cos(2π phase)` | 2 | 1 |
| Reference joint position minus standing pose | 12 | 1 |

Projected gravity is the inverse body-to-world quaternion applied to `(0,0,-1)`. Previous correction resets to zero. The actor produces 12 values: clip to `[-1,1]`, compute `reference_q + 0.25 * action`, then clip to hard joint limits.

Standing pose is `(-.1,.9,-1.8, .1,.9,-1.8, -.1,.9,-1.8, .1,.9,-1.8)`. Hard limits are hips `[-1.0472,1.0472]`, front thighs `[-1.5708,3.4907]`, rear thighs `[-.5236,4.5379]`, and calves `[-2.7227,-.83776]`. Gains are `kp=(20,20,40)*4`, `kd=(1,1,2)*4`; effort limits are `(23.5,23.5,45)*4`. Policy period is 0.02 s; physics period is 0.005 s.

Playback has a 0.50 s standing entry hold, 4.3 s source played at a 1.5 time scale, and 0.75 s exit hold: total 7.70 s. Phase is `clamp((elapsed-.50)/6.45,0,1)` and source time is `phase*4.3`.

## Bundle

The runtime requires five files:

- `model.ts`: deterministic TorchScript mapping batch `N×56` to `N×12` raw actions.
- `policy.yaml`: exactly `model: model.ts`, `observation_adapter: go2_reference_v1`, `action_adapter: go2_reference_correction_v1`, `metadata: metadata.json`, `reference: reference.npz`.
- `metadata.json`: format version 1, observation/action dimensions, joint/foot names, standing pose, action scale, joint limits, gains, effort limits, policy period, hold times, time scale, source duration/hash, and `observation_normalization: none`.
- `reference.npz`: authoritative original dense reference.
- `provenance.json`: source provenance including matching `source_sha256`.

The selected reference hash remains `8d690c4796a5b006f44396eae67354a54afa4d940b7f319e834748956efbc5f0`.
The bundle declares `action_name: marking` and `playback_mode: once`, with one
cycle and no cycle pause. Marking uses the same [named reference-policy contract](reference-policy-v1.md)
and loader as tap: reference and model hashes are checked against provenance.
Its model weights, reference samples, actor ABI and 7.70-second schedule are unchanged.
The old marking-only adapter identifiers are no longer supported.

## Runtime supervision

`WALK → RAMP_TO_ZERO → SETTLE → ANIMATE → RETURN → WALK`.

`M` requests marking; `B` only ramps commands to zero. Requests are accepted in WALK without queuing. `Z` cancels before ANIMATE and zeros commands; `X` zeros velocity/yaw. All six commands ramp over 0.5 s. Movement input during the transition is discarded; event flushing and repeat suppression prevent stale triggers on reentry.

SETTLE requires advancing state ticks, receive age ≤0.10 s, finite valid state, tilt ≤0.20 rad, gyro norm ≤0.25, joint-speed RMS ≤0.5, and standing joint-error RMS ≤0.15 continuously for 0.30 s. A 3 s timeout returns to zero-command walking. Entry and return blend for 0.30 s. Animation state resets on entry; walking state resets before return inference. On hardware, a state-stream reset or invalid model output stops the controller and sends damp commands. In simulation, stale/invalid state suspends control and clears playback/history; fresh state resumes with neutral commands. Invalid model output stops the simulation controller.

The nominal and robust tasks share the same policy interface. Training randomization belongs in task configuration; [physics differences](../cleanup-backlog.md) between training and deployment remain explicit.
