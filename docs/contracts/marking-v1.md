# Marking contract v1 — frozen 2026-09-11

T0 selects reference-plus-correction. Source endpoints equal standing targets;
raw reference is kinematic, and balance/closed-loop feasibility is unproven.
Training task ID: `Go2RLSkills-Go2-Marking-v1`. No walking dependencies.

## Reference and portable inputs

Tracked `data/marking/leg-lift-mark.{npz,json}`, external handoff and provenance
hash manifest travel with training branch. NPZ SHA256
`8d690c4796a5b006f44396eae67354a54afa4d940b7f319e834748956efbc5f0`.
Joint order FL,FR,RL,RR, each hip_joint,thigh_joint,calf_joint (full names
`FL_hip_joint`, etc). Foot order FL,FR,RL,RR. Always map names, never assume
source/model order. WXYZ quaternions map body to world, right-handed Z up;
gravity in body is inverse quaternion applied to (0,0,-1).
Anchor base position at initial XY and heading; retain source vertical height.
Validate finite arrays, unique exact name sets, increasing timestamps, normalized
quaternions (tolerance 1e-5), format_version=1, robot_id=go2. Missing BOTH optional
pin arrays means false/zero; partially missing pin fields are invalid.
Linear joints/positions and shortest-arc SLERP at actual irregular timestamps.
At exact samples use their Boolean flags; between samples grounded/contact_satisfied
use endpoint conjunction. Pins are exact-sample only; never propagate/interpolate.
Grounded means intent, not actual contact. Derivatives use actual time differences.

T1 public API in `go2_rl_skills_v1.marking.reference`: `MotionReference.load(path,
joint_names=JOINT_NAMES, foot_names=FOOT_NAMES)`; `.sample(times)` returns dict of
NumPy arrays with original semantic field names, `.duration` float, `.timestamps`,
`.joint_names`, `.foot_names`. Scalar input returns unbatched arrays. Export
resampling uses 0.02 seconds in episode time and includes final endpoint.
T1 `marking/abi.py` owns pure NumPy constants and `build_observation(gyro, gravity,
q, dq, previous_action, reference_q, phase)` and `action_targets(action, reference_q)`.

## Actor and action

56 float32 values, no history: gyro body (3, scale1), projected gravity (3, scale1),
q-reference_q (12, scale1), dq (12, scale0.05), previous clipped normalized
correction (12, scale1), sin(2*pi*phase),cos(2*pi*phase) (2),
reference_q-standing_q (12, scale1). No world position, linear velocity, contact
or privileged fields. No running observation normalization; exporter must reject
or explicitly fold non-identity normalizers. Previous correction zero on reset.
Action is 12 float32, clipped [-1,1], q_des=reference_q+0.25*action; then hard
position clip. Standing q=(-.1,.9,-1.8, .1,.9,-1.8, -.1,.9,-1.8, .1,.9,-1.8).
Hard ranges: hips [-1.0472,1.0472], front thighs [-1.5708,3.4907], rear thighs
[-.5236,4.5379], calves [-2.7227,-.83776]. kp=(20,20,40)*4;
kd=(1,1,2)*4; effort=(23.5,23.5,45)*4. Training armature=(.01,.01,.02)*4.
Unitree motor map=(3,4,5,0,1,2,9,10,11,6,7,8). Policy dt=.02, physics dt=.005.
Encoder bias is observation-only; never silently bias reference targets.

## Episode and dynamics

Full standing entry hold .50 s, source playback slowed by 1.5 (4.3*1.5=6.45 s),
standing exit hold .75 s; duration 7.70 s. Phase=clamp((elapsed-.50)/6.45,0,1).
Reference source time=phase*4.3; completion only after exit hold. Standalone reset
joint offsets +/- .025 rad, yaw +/- pi, base XY +/- .05m, zero velocity.
Nominal task inherits the walking-training robot and complete flat simulation
configuration unchanged. Training feet: priority1,condim3,friction(.6,.005,.0001),
solimp(.9,.95,.023,.5,2). Deployment remains priority1,condim6,friction(.4,.02,.01),
solimp(.9,.95,.001,.5,2). Record the difference; do not tune nominal physics.
Nominal stage disables pushes and dynamics randomization. Robust stage uses foot
sliding friction [.35,.55] (other coefficients unchanged), base CoM x/y +/-.005m,
z +/-.003m, encoder bias +/-.005rad, gyro noise +/-.05rad/s, joint noise +/-.003rad,
velocity noise +/-.10rad/s, gravity noise +/-.01. Training optional horizontal
velocity kick <=.10m/s at intervals 2–4s, never described as force. Held-out eval
uses finite forces 5N and 10N for .10s in +/-X/Y at source phases .25,.50,.75;
report nominal vs disturbed separately. Randomization enabled only in robust task
variant/explicit option after nominal feasible checkpoint; do not launch training.

Rewards prioritize RL joint/clearance and body roll/quaternion tracking; soft
other-joint tracking plus support contact/slip, drift, action-rate, effort and
limit costs. No stand-still objective during lift. Nonfoot contact/fall invalidates
completion. Evaluate whole episodes from reset, never only random-phase samples.
Diagnostic targets over 20 nominal episodes (not rigid fidelity acceptance): >=19 completions; disturbed >=80%; no NaNs,
falls or hard-limit excursions in accepted episodes; roll RMSE <=.15rad, RL joint
RMSE <=.20rad, RL peak clearance >=70% reference and timing-adjusted height RMSE
<=.04m; grounded support RMS horizontal slip speed <=.10m/s; XY drift <=.20m;
return stance joint RMSE <=.12rad, gyro norm <=.25rad/s and joint speed RMS<=.5rad/s
for last .30s. Report effort saturation fraction (target <=5%) and all metrics
including rejected episodes, separately by perturbation. These are measurements to report, not claims that the clip is feasible.
Final motion-intent review uses rendered episodes with the user; balance-related
foot repositioning is permitted. See superseding user clarification below.

## Export bundle

Directory `policy.yaml`, `model.ts`, `metadata.json`, `reference.npz` and
`provenance.json`. policy.yaml keys model:model.ts,
observation_adapter:go2_marking_v1, action_adapter:go2_marking_correction_v1,
metadata:metadata.json, reference:reference.npz. Metadata carries format_version=1,
obs_dim=56, action_dim=12, joint_names, foot_names, standing_q, action_scale=.25,
joint_limits (12x2 lower/upper array), kp,kd,effort_limits,policy_dt=.02,entry_hold_s=.5,exit_hold_s=.75,
time_scale=1.5, source_duration=4.3, source_sha256, observation_normalization=none.
reference.npz is original authoritative reference (same source schema/hash).
TorchScript maps batch Nx56 to Nx12 deterministic raw action, no runtime history.
Export CLI validates shape, finite output and eager/script parity on seeded CPU
inputs; real checkpoint parity and tracking remain post-training checks.
Deployment is self-contained, with no training-repo dependency.

## Supervisor and events

WALK -> RAMP_TO_ZERO -> SETTLE -> ANIMATE -> RETURN -> WALK.
B ramp only, M mark, Z cancels accepted request before ANIMATE (and zeros all),
X retains zero velocity/yaw semantics. Ramp all six linearly over .5s, independent
of input updates. Ramp-only returns to WALK at zero. Animation events only eligible
in WALK; all other states drop immediately, no latch/queue. Movement inputs in
non-WALK drop and cannot become later commands. At every state boundary flush
terminal buffered input and pending events; suppress M/B repeats until .30s input
silence (terminals do not provide key-up); events are timestamped/epoch-tagged so
pre-boundary events cannot become eligible after reentry.
SETTLE requires advancing LowState tick and receive age <=.10s, finite unit IMU
quaternion (norm within .05), all joint/gyro finite, tilt <=.20rad, gyro norm<=.25,
joint speed RMS<=.5 and stand joint RMSE<=.15 for .30s continuous dwell. No required
foot-force signal because bridge/hardware parity is not established. Timeout 3s
aborts playback and returns WALK zero. Cancel during ramp/settle returns WALK zero.
ANIMATE starts own elapsed clock, finishes once at 7.70s, RETURN blends .30s from
last animation targets to zero-command walking targets. Entry blends .30s during
entry hold from previous walking targets. Reset walking previous action, history,
phase clock before first RETURN inference; reset animation on entry; never reuse
stale runtime state. Stale/invalid state or nonfinite/wrong-shape output causes
controlled exception through existing exit damp path, never publish invalid targets.
One LowCmd publisher remains. Preserve hardware takeover and emergency exit.
No hardware contact; future simulator integration domain1/lo only.

## Independent checks before training

Separate validators own tests, not implementation: permuted names, irregular
sampling/SLERP/contact/pins, ABI and target parity, fake actor export/load, every
trigger state, buffering/repeat boundaries, six-command ramp, cancel/timeout,
settle dwell, completion/reentry resets, stale/invalid state/output. CPU config
construction and non-training forward/physics probes where supported. GPU dynamic
checks may be deferred with exact reason; training always waits for GPU/W&B handoff.

## Superseding user clarification — 2026-09-11

This section overrides earlier nominal contact/solver and fidelity-gate text.
Preserve inherited walking-training Go2 model, gains, actuator limits/armature,
contact and flat MuJoCo settings; do not override to deployment (.4/condim6/.001).
Nominal training feet retain shared asset (.6 sliding, condim3, solimp width .023);
deployment remains (.4,condim6,width .001). Report this residual parity gap.
Explicit robust-stage DR alone may vary parameters within documented ranges.
Fidelity numerical thresholds are diagnostics only, not acceptance requirements.
Training/evaluation should measure all stated metrics and completion/falls while
allowing balance-related foot repositioning; final assessment of recognizable
roll/leg-lift/shake and recovery is by rendered episodes with the user.
No gains, limits, masses, gravity, solver changes to improve apparent tracking.
