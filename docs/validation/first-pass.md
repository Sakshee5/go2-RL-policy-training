# First-pass consolidation and validation

2026-09-28. This describes the new monorepo, separate from archived prototype evidence.

## Ready for review

The checkout includes motion authoring/headless export, baseline and stand tasks, posture/V5 training, nominal/randomized marking training, policy export, shipped V5 and marking models, evaluation, DDS teleoperation and the corrected Unitree simulator bridge. Existing package and CLI names remain available. V6, ball and rough-terrain experiments remain in the original repositories; the V4 configuration helper remains because V5 builds on it.

First-party source is directly integrated. Three application environments have independent locks; the artifact-transfer scripts have a small fourth utility environment. Raw Go2 XML/meshes, motion records/serialization/reference loading, and posture policy configuration have shared implementations. The original application imports are compatibility facades where needed. No original checkout was edited, no Hugging Face upload or model download was needed, and no robot was contacted.

## Important behavior correction

Cross-environment ABI checks found an inherited deployment bug in quaternion-to-projected-gravity conversion. The old inverse rotation had the wrong sign on its double-cross term. A 180-degree X rotation returned `[0,0,-3]` instead of `[0,0,1]`.

The correction has seven independently derived rotation-matrix regression cases, including identity, positive/negative right-angle rotations, half-turns, quaternion sign invariance and unit gravity norm. The training-to-runtime comparison passes without relaxing its `2e-6` tolerances. This changes V5 and marking observations when the base is tilted: **hardware behavior needs revalidation**, despite the retained model files and simulator settings.

## Completed checks

| Check | Result |
| --- | --- |
| Fresh application environments | Installed each component into a new local environment with its committed lock; native CycloneDDS rebuilt from recorded revision. |
| Independent Git clone | Cloned the committed repository to `/tmp/go2-monorepo-clone-check`, installed animator with its locked dependencies, and loaded the model. All three first-party package imports resolved inside that clone. Training/deployment were tested in fresh environments in the main checkout, not separately bootstrapped in this clone. |
| Critical dependency comparison | Existing versions preserved, including MuJoCo 3.11.0 / 3.12.0 / 3.13.0, Torch 2.7.1 variants, W&B 0.28.2 and Warp 1.17.0. Animator gains PyYAML through shared contracts. |
| Training suite | 38 passed, including reference validation, export, task configuration and registration idempotence. |
| Deployment suite | 42 passed, including the seven new rotation cases; supervisor, stream reset and per-step PD tests retained. |
| Animator suite | 42 passed, including actual local Viser server integration, IK, session behavior, serialization and trajectory generation. |
| Cross-environment suite | 3 passed: export/load plus eight sequential ABI comparisons, shipped-model inference, and asset loading in all three environments. Uses isolated interpreters from temporary working directories; no optional sibling-checkout skips. |
| Source/provenance checks | 68 passed: assets, bundles and reference hashes; retained physics/task configurations; upstream Git pins; portable local package paths. |
| Marking forward smoke | Nominal and randomized configurations each stepped 8 times with 2 CPU environments; finite observations/rewards and unchanged walking physics configuration. |
| V5 PPO smoke | One CPU iteration, 4 environments, 24 steps/environment; saved `model_0.pt`, training configs, TensorBoard data and ONNX export. This is execution validation, not a useful newly trained policy. |
| V5 exporter | Exported the shipped source checkpoint; output was bitwise equal to the shipped TorchScript model on 128 seeded 50-dimensional inputs. |
| Animator CLI | Territory-marking export produced 176 samples, no flagged contact/pin failures. |
| Built wheels | Built and installed description/contracts/animator wheels into a separate environment. Export from `/tmp` succeeded using installed assets; all 16 NPZ fields exactly matched the editable-install export. Wheel contains the XML and all 16 meshes. |
| Native DDS/CRC | Loaded `libddsc.so.0.10.2` and Unitree native CRC library from the new setup. |
| Corrected-runtime DDS | Actual controller + keyboard PTY + loopback DDS, domain 121 on `lo`: full WALK→RAMP→SETTLE→ANIMATE→RETURN→WALK; pause and physical reset handled; clean exit. Max tilt 0.349 rad, minimum base height 0.226 m, zero non-foot contact steps. |

The DDS check uses the deployment model, 5 ms PD updates, first-command gating and 25 seconds of wall time. It tests one standstill-entry marking sequence. It does not establish model parity, moving-entry robustness, long-duration stability, GUI rendering quality or hardware acceptance.

The one-iteration training smoke used TensorBoard locally, so it needed no W&B credentials and created no remote run. W&B integration remains in the existing training stack. No CUDA training run was performed in this migration; the CUDA extra is locked but still needs an execution check on the intended team machine.

Sandbox networking prevented the animator's local server tests and initial DDS interface enumeration. Those checks passed when rerun with local networking available. Package metadata/download access also required the normal network-capable execution path; there was no change to package requirements to bypass these restrictions.

## Reproduce the main checks

From the repository root after `./scripts/bootstrap.sh all`:

```sh
./scripts/go2 train python -m pytest simulation/go2/mjlab/tests -q
./scripts/go2 deploy python -m pytest robots/go2/runtime/tests -q
./scripts/go2 animate python -m unittest discover -s tools/robot_animator/tests -t tools/robot_animator -v
python3 -m unittest discover -s tests/integration -v
./scripts/go2 train python scripts/check_migration.py
./scripts/go2 train python training/recipes/go2/check_marking_pretraining.py \
  --device cpu --steps 8 --num-envs 2 --output outputs/validation/marking-forward.json
./scripts/go2 train train Go2RLSkills-Go2-Posture-Speed-v5 \
  --gpu-ids None --env.scene.num-envs 4 --agent.max-iterations 1 \
  --agent.num-steps-per-env 24 --agent.logger tensorboard --agent.run-name monorepo-smoke
./scripts/go2 deploy python -I tests/integration/dds_loopback.py
```

Use an unused simulation domain when other DDS processes are running. The loopback check cannot select hardware mode or a physical NIC. It is deliberately separate from automatic unit-test discovery.

The source/provenance, dependency comparison, forward-step, DDS, wheel and export-parity JSON records are under [evidence](evidence/README.md). Bulk build products, generated trajectories, test logs and the smoke-training checkpoint remain in ignored `outputs/` and `logs/`.

## Suggested review

1. Inspect the [directory/ownership map](../architecture.md) and [decisions](../decisions.md).
2. Launch animator with the root quickstart and export the sample clip.
3. Follow the [runtime README](../../robots/go2/runtime/README.md) for V5 walking and the marking example in simulation.
4. List the retained training tasks, inspect the V5 and marking definitions, and optionally repeat the bounded training command above.
5. Review the corrected gravity calculation and the [cleanup backlog](../cleanup-backlog.md) before another hardware session.

Next priorities are a measured common training/deployment physics baseline, MuJoCo version alignment, generic animation bundle semantics, and colleague-machine/GPU/hardware validation. New containers and broader experiment ports can follow those decisions.
