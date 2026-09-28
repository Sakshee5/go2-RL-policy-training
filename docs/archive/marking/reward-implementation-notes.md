# Marking reward design and implementation notes

Implementation session: 2026-09-11. These are engineering observations before
training, not results of reward tuning. No optimizer step, W&B run, walking-policy
training dependency, or hardware experiment has occurred.

## Objective and deliberate limits

The goal is recognizable tilting, rear-left leg lift/shake, balance, and recovery.
The achieved animator NPZ is the dense kinematic reference; it is not evidence of
physical balance. Timing is slowed by 1.5, with .50s entry and .75s exit holds.
Reference-plus-correction targets use the original Go2 PD gains and hard limits.
The 12 corrections are clipped to +/-1, scaled by .25rad, and added to reference
joints. This gives the learner bounded authority to move support feet and body.
Whether .25rad is enough is a training question; it has not been demonstrated.

Robot/contact/simulation parameters are inherited from walking training, but
**the reward dictionary is specific to this animation**. There is no inherited
gait, velocity-command tracking, upright-roll or stand-still objective. In
particular, touching all four feet or maintaining a level body is not the goal
when the reference deliberately frees the rear-left foot and tilts the trunk.

## Implemented reward terms

The table documents the actual pre-training code in
`src/go2_rl_skills_v1/tasks/go2/marking.py`. Weights are initial design choices,
not empirically optimized numbers. MJLab applies its normal reward time scaling.

| Term | Weight | Measurement and purpose |
|---|---:|---|
| Rear-left joints | +2.0 | `exp(-mean((q_RL-qref_RL)^2)/.04)`; emphasize the characteristic leg motion. |
| Other joints | +.5 | `exp(-mean(other joint errors squared)/.12)`; intentionally softer so support joints can correct balance. |
| Body roll | +.5 | `exp(-(gravity_body_y-reference_gravity_body_y)^2/.04)`; tracks the reference tilt, not zero roll. |
| Body quaternion | +.25 | `exp(-(1-abs(dot(q_body,q_reference)))^2/.02)`; orientation is WXYZ and reference yaw is anchored to reset heading. Quaternion sign is immaterial. |
| Rear-left clearance | +.5 | `exp(-(actual sole height-reference sole height)^2/.01)`; foot sphere radius .022m, signed reference height from the supplied trajectory. |
| Intended support contact | +.2 | Fraction of intended support feet with measured contact; free-foot contact is not rewarded or required. |
| Support slip | -.05 | Sum of horizontal foot speed squared over reference-grounded feet only; allows corrections but discourages skating. |
| XY drift | -.1 | Squared displacement from episode reset XY, rather than distance to global world origin. |
| Action rate | -.03 | Change in normalized policy correction; discourages abrupt corrections. The authored reference itself can still move. |
| Effort | -.0005 | Mean squared actual actuator force; uses MuJoCo's PD actuator output, not the unused effort-target buffer. |
| Joint limits | -.5 | Existing generic joint-limit cost with the original robot limits. |

Failure termination includes excessive tilt and measured nonfoot contact;
timeout represents the full 7.70s episode. Joint, orientation, clearance, slip,
drift, saturation, and return-to-stand metrics are also measured independently of
reward. Numeric fidelity targets are diagnostics; rendered motion intent remains
a user review. Reward sum alone is not an acceptance criterion.

## Implementation iterations and surprises

1. **Physics preservation needed an explicit invariant.** An early agent draft
   multiplied gains/effort limits and was rejected during coordinator review.
   Those values were restored before acceptance. A proposed contact override to
   match deployment was also withdrawn after the user clarified the no-tuning
   requirement. The final preflight compares robot articulation/collisions and
   the complete simulation configuration with existing walking training.
2. **Name the measurement, not just the term.** The first task draft had a term
   called clearance returning zero and a body-roll term penalizing an upright
   gravity component. Tests of reward names/shapes did not catch this. Behavioral
   tests now compare matching vs deliberately wrong clearance/tilt and ensure the
   authored pose scores better. This is a lesson about validating reward meaning.
3. **Quaternion conventions create plausible sign errors.** For WXYZ body-to-world
   orientation, body gravity is inverse rotation of `(0,0,-1)`. Its Y component
   is `-2*(y*z+w*x)`. The initial implementation had the opposite sign. Tests now
   use a nonzero reference roll, not only identity quaternions. Reference yaw must
   follow the randomized reset heading, or a legitimate reset gets penalized.
4. **Grounding intent is not contact detection.** NPZ Boolean grounding selects
   which feet should support; measured contacts are separate. Averaging contact
   over all four feet rewarded the wrong behavior during leg lift. The corrected
   reward normalizes only by intended supports. Entry/exit holds explicitly mark
   the standing supports rather than silently creating an empty support mask.
5. **PD effort has a different data path.** `joint_effort_target` is zero when PD
   targets drive the robot. The tempting `joint_torques` accessor in this pinned
   MJLab raises `NotImplementedError`. `actuator_force` exposes actual scalar
   actuator output and is the quantity used in the final effort cost.
6. **Reset ordering matters.** Reset events write generalized positions before
   derived world position/quaternion tensors refresh. Capturing the anchor from
   a stale derived tensor caused heading errors. The action term now captures
   reset XY/yaw from the newly written free-joint qpos. Prior correction is zeroed.
7. **Irregular timestamps exposed an endpoint bug.** The clip has 218 samples,
   10/20ms intervals, and a 4.3s endpoint. Independent tests found that the exact
   endpoint originally selected penultimate continuous values. Sampling now
   preserves exact sample values; shortest-arc quaternion interpolation and
   conservative Boolean/pin semantics are tested separately.
8. **Cache reference data, preserve ABI order.** Reloading the NPZ in every
   observation/reward/physics call would serialize GPU work through CPU I/O.
   Reference/grounding/height/quaternion tables are prepared once and kept on the
   environment device. Canonical FL/FR/RL/RR order is maintained through explicit
   indices even though actuator compilation groups hips, then thighs, then calves.
9. **Producer/consumer tests matter more than plausible JSON.** The initial export
   and deployment loader disagreed on joint-limit layout and provenance fields.
   Tests now export a synthetic raw RSL-RL checkpoint and load the resulting
   bundle in the real deployment adapter, checking action shape/parity.
10. **Sandbox GPU access looked like a driver problem.** Native CPU checks were
    useful to expose functional issues first. The repaired driver is accessible
    outside the sandbox: Torch2.7.1+cu128 and CUDA environment forward steps work.
    No driver or physics workaround was necessary.

## What the untrained probe does and does not show

The final native probe uses the original walking-training scene/options and a
zero correction actor. One nominal and 24 scheduled disturbance cases all fail
on nonfoot contact before the first scheduled force pulse. The nominal case ends
at 1.28s; it reaches about 9.5% of the reference peak rear-left clearance. These
are **partial failed episodes**, not full-clip fidelity measurements. No push was
actually delivered, so this run provides no force robustness evidence.

An evaluator review caught two misleading edge cases: the floor lives in a named
`terrain` body rather than MuJoCo world body0, and a failed-early clearance ratio
must use the full source peak rather than the tiny reference peak reached before
failure. Contact failure now uses the task's >10N threshold, and outputs retain
delivered-push duration and the early failure. Provisional full-clip metrics from
before this contact-check correction are superseded.

This is a diagnostic of direct PD reference playback, not a trained policy
comparison. It does not show that correction learning will or will not succeed.
The native MuJoCo evaluator and batched MuJoCo-Warp backend also need a learned
checkpoint comparison after training; sharing configuration is not proof of
identical numerical dynamics.

One final checkpoint/config test also caught MJLab’s saved YAML tuple tags.
The exporter now accepts the specific tuple-sequence tag emitted by the real
config writer; tests use that writer instead of only handcrafted YAML lists.
Unknown object-construction tags remain rejected.

## Questions to log during future training iterations

For each change, record checkpoint/run/seed, the observed failure in full episodes,
the hypothesis, the exact reward/reference change, and before/after videos and
metrics. Keep nominal and perturbed episodes separate and retain failures in the
report. Useful questions for this one clip:

- Does tilt appear while rear-left motion remains recognizable, or does reward
  favor small joint corrections with too little body motion?
- Are support-foot adjustments doing useful balancing, or skating for reward?
- Does the exit hold recover quietly without relying on a walking policy?
- Does clearance scoring preserve the shake/lift sequence, rather than merely a
  high static foot? Inspect the dense trajectory, not just maximum height.
- Is bounded correction authority sufficient under unchanged gains/model?
- Do noise and force pushes reduce fidelity mainly during the leg-up hold?

Start nominal, inspect full clips, then introduce explicit DR. Do not adjust
nominal physics/gains, report a high reward as success, or generalize from one
animation prematurely. A future multi-animation design should reuse lessons from
recorded failures, not turn this demo into a framework now.

## Initial nominal training run — 2026-09-11

User authorized 512 environments / 1,500 iterations in W&B
jsmith242-chewy/go2-animation-test-v0, run17d01185. No reward or physics parameters
were changed to launch this run. Source/config snapshot is archived under
logs/marking-launches/20260911T170229Z.

Launch lesson: GPU processes launched outside the execution sandbox are not
visible to the sandbox process list. The original process was initially mistaken
for an exited process. A retry reused its W&B ID and failed before optimizer
training on a config conflict; the original continued normally. W&B and the
host process were then verified outside sandbox: active original PID63409,
remote metrics advancing, only the original run training. Future monitoring must
use host process visibility plus advancing log/remote metrics before retrying.

At roughly iteration300, mean training episode length reached385 steps (7.7s),
with mean reward about26.7. This is training evidence only. Independent full
episodes and rendered motion are required to assess intended tilt/lift/shake.

### Future tuning knob: permitted support-foot repositioning

User observation during the initial run: the front feet may need to splay outward
to support the robot during the tilt. Some feet should potentially be allowed to
slip/reposition. Keep this run unchanged and consider the knob if its results show
a balance/fidelity limitation.

The current -.05 support-slip term sums horizontal foot velocity squared over
reference-grounded feet. It does **not** distinguish useful repositioning from
unwanted skating and does not require measured contact in its mask; even a brief
repositioning step of an intended support can incur a cost. Grounded reference
intent means vertical support intent, not an immutable world-XY foot anchor.

Possible small follow-up experiments, only after reviewing this run:

- Lower per-foot slip weights for FL/FR while retaining rear support penalties.
- Reduce the cost during tilt-entry/exit; retain it during the leg-up hold.
- Allow a modest velocity/displacement tolerance before charging the penalty.
- Distinguish contact slip from an intentional lifted-foot repositioning step.

Compare tilt, rear-leg motion, falls, front-foot displacement and final support
stance in full videos. Do not judge the change just by its lower slip cost.
If source annotations are added later, separate contact intent from permitted
horizontal mobility; do not overload the existing grounded/pinned semantics.
This is an observation for reward tuning, not a physics/friction/gain adjustment.

### Checkpoint 300 observation

Independent native MuJoCo evaluation completed 18/20 nominal episodes and 17/24
held-out force cases; all failures were falls, with no NaNs or hard-limit
excursions. One case fell before its scheduled push. See evaluation-300-review.md
for force delivery and metric caveats. A successful rendered nominal episode
(checkpoint-300.mp4 in the launch directory) shows rear-left leg lift, body tilt,
and return in inspected frames at 1, 2.5, 4, 5.5 and 7 seconds. These stills do
not establish shake quality or consistent reliability. No reward, physics or
controller changes were made in response; finish the original budget and compare
its final checkpoint before choosing any follow-up experiment.

### Final checkpoint 1499: initial nominal run completed

W&B run 17d01185 finished all 1,500 iterations (512 environments, seed42).
Independent native CPU evaluation: 20/20 nominal and 24/24 prescribed force
cases completed, with no falls, NaNs or hard-limit excursions. All pushes were
actually delivered for 0.10s. See evaluation-1499-review.md and the raw launch
artifacts. Final mean nominal/disturbed support-slip RMS is 0.0988/0.0996 m/s,
XY drift 0.0543/0.0567 m, and return joint RMSE 0.189/0.188 rad. That last value
exceeds the earlier 0.12 diagnostic; it is not automatically a failure given the
user's allowance for a different balanced stance. It still matters for the
walking handoff. No weights or model/gain/physics settings changed during this run.

The exported bundle passed eager/TorchScript parity and produced a rendered
nominal episode at checkpoint-1499.mp4. Inspected frames at 2.5/4/7 seconds show
rear-left lift with body tilt, then four-foot support. User video review is still
needed for motion intent and shake quality. These are finite native simulation
samples, not hardware or deployment-bridge acceptance. The front-foot mobility
knob remains a documented follow-up; these results alone do not justify changing
it before reviewing where the feet actually reposition and the walking handoff.


Post-training deployment integration lesson: the bundle loader created joint-limit
tensors from float64 NumPy metadata, promoting animation targets to float64 and
breaking the float32 walking/animation blend. The deployment adapter now explicitly
loads limit tensors as float32; limit values, gains, physics, actor weights and
training are unchanged. A real learned-adapter integration check exposed what
isolated numerical equality tests missed. Regression validation checks dtype as
well as values. Temporary probes must match actual scene, control timing, per-step
PD and adapter reset/hold behavior; a probe-local cast would hide the real bug.


Interactive follow-up: the user observed falls in the real DDS/GUI path. The
earlier native handoff probe closed PD each physics step, while the vendor bridge
held computed torque between messages. A controlled comparison reproduced a fall
without changing any reward or physical parameter. See interactive-failure-review.md.
Lesson: validate the actual low-level command semantics and transport timing before
attributing instability to support-slip weights or training reward design.
