# Interactive marking failure investigation — 2026-09-11

The user reported falls during the actual keyboard/DDS marking sequence, both
from walking and standstill, and new `LowState tick did not advance` exceptions.
The earlier in-process handoff probe was insufficient: it recomputed PD every
physics step, unlike the actual vendor DDS bridge. Its success did not validate
that bridge. No new training or nominal physics/gain tuning was performed.

## Reproduced actuator timing mismatch

The vendor `LowCmdHandler` computes torque once when a command arrives and stores
it in `data.ctrl`. At a 20ms policy interval and5ms physics step, that torque is
held for four steps. MJLab position actuators instead recompute feedback torque
with current joint state each physics step. The intended LowCmd contract supplies
position/velocity targets, gains and feedforward torque, so the simulator should
retain those commands and keep closing the PD loop between message arrivals.

A controlled native comparison used the same deployed learned actor, raw deployment
model, target cadence and gains. Only the feedback-update timing differed:

| Feedback evaluation | Outcome | Maximum absolute roll |
| --- | --- | --- |
| Every5ms physics step | Full7.70s clip; no tilt/base-height-defined fall | 0.317rad |
| On50Hz command arrival; held torque | Fall at4.87s | 1.226rad |

This establishes a concrete failure mechanism. It does not isolate all effects
of asynchronous DDS/GUI execution. Full raw evidence is in
`evidence/interactive-parity-audit.json`.

The project-owned simulator adapter now caches an immutable copy of LowCmd and
recomputes its PD expression immediately before each physics step, using current
qpos/qvel mapped through actuator joint IDs. Reading sensordata here could add a
physics-step delay. Command values, effort limits, XML, contacts and gains are
unchanged; no vendored source was edited. A simulator rewind clears the old command.

## Controller stream regression and timing

The new strict `tick <= previous_tick` exception was a regression: asynchronous
sampling can return the same sample twice, and reset rewinds simulation time.
The controller now skips duplicates, waits for fresh samples, and cancels the
active behavior on a simulator reset or prolonged invalid/stale stream. It clears
policy histories and teleop commands/events before returning to neutral WALK
on resumed state. Hardware still stops on a real stale/invalid stream.

Simulated ticks now encode milliseconds. Simulated policy scheduling, reference
phase, settle dwell and blends use simulator progress rather than wall time, so a
slow GUI cannot speed the reference relative to physical simulation. Both simulator
and controller must be restarted together after this update. The controller logs
state transitions. A paused/reset animation is canceled, not resumed mid-motion.

## Remaining model differences

These existed between the walking-training environment and deployment; they are
recorded for robustness work, not silently matched to obtain success:

- Training feet: sliding friction0.6, condim3. Deployment feet: friction0.4,
  condim6, different torsional/rolling coefficients and contact softness.
- Training and deployment have different solver settings, as recorded in the audit.
- DDS latency, observation age and GUI scheduling remain distinct from synchronous
  training. The initial run was nominal, not the configured domain-randomized run.

The actuator contract fix is supported by direct reproduction. It does not prove
hardware readiness or eliminate those remaining gaps. Separate validation uses
actual loopback DDS and the controller, followed by the user's GUI test.


## Validation of the corrected implementation

Independent deployment suite:37 tests pass, including duplicate samples,
control cadence, simulated milliseconds, backward ticks, stale/invalid recovery,
supervisor epoch reset, immutable command caching, actuator-to-joint mapping,
current qpos/qvel feedback despite stale sensors, and clearing a reset command.

Actual headless DDS loopback (isolated domain121/lo) used the production bridge,
real V5/marking bundles and controller CLI with an automated PTY M key. Physics
waited for the controller's first LowCmd to avoid startup free-fall. It began
from standstill under the walking policy. Logged transitions: RAMP2.02s,
SETTLE2.52s, ANIMATE2.82s, RETURN10.53s, WALK10.83s. Over the recorded run,
maximum tilt was0.358rad, minimum base height0.227m, and non-foot ground contacts
were zero. A0.25s pause and simulator reset were injected after completion;
the controller canceled interrupted state and exited normally on test shutdown
without a traceback. See evidence/interactive-dds-check.{json,log,py}.

The first ungated DDS harness run was confounded by unactuated startup and did
not establish marking acceptance; the corrected run above supersedes it. This
result is one headless standstill-entry episode, not a GUI stress test, physical
moving-walk entry validation over DDS, or hardware acceptance. User GUI retest
is next, using the same commands after restarting both processes. No retraining
is required for the bridge/controller corrections. No automatic fallen-pose
recovery has been added.
