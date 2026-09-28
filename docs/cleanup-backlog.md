# Cleanup backlog

The first pass reorganizes existing functionality and removes clear duplication. These follow-ups are intentionally separate from that move.

## 1. Establish a common Go2 physics baseline

The source inspection found training foot friction `0.6` and `condim=3`, while deployment records friction `0.4`, `condim=6`, and different solver/contact settings. These are consequential differences between otherwise similar environments. The shared raw asset extraction does not resolve them.

Provenance: the training asset adapter came through the marking training worktree (`d915ab8d…`); the deployment model/bridge came through the marking deployment worktree (`bf3f2209…`) and its pinned Unitree MuJoCo dependency. See [source inventory](source-inventory.json), [asset provenance](migration/go2-asset-provenance.md), and [interactive failure review](archive/marking/interactive-failure-review.md). Preserve the imported settings until their consequences have been measured.

Next: capture compiled model and controller settings side by side, including contact dimensions, friction, softness, solver, timestep, control rate, actuator limits, and PD behavior. Select one named baseline and make training deviations explicit as task configuration or domain randomization. Compare standing, walking, and marking behavior before adopting it. Acceptance should include reproducible configuration dumps and regression rollouts, followed by robot verification before claiming hardware equivalence.

## 2. Investigate MuJoCo version consolidation

Existing version choices may reflect package creation dates rather than real incompatibility. Inventory each simulator/API requirement, choose a candidate common version, and run animator IK/export, training construction/rollouts, and deployment bridge checks. Keep independent application environments even if the versions align. Update locks only with recorded results; avoid making a version upgrade indistinguishable from the import.

## 3. Generalize marking playback deliberately

The runtime currently checks the supported marking clip/bundle. Arbitrary animator output is not a drop-in learned policy. Define a versioned reference/policy metadata contract, timing and adapter compatibility, and transition requirements before broadening loader acceptance. Add a second independently authored clip as the acceptance example and retain rejection checks for incompatible bundles.

## 4. Finish colleague onboarding and release verification

Run the quickstarts from a fresh clone with only documented dependencies and selected model artifacts. Record CPU, GPU, native DDS, and GUI prerequisites separately. Validate simulator/inference interaction after the code move; historical marking evidence is useful context, not a substitute. Confirm selected artifacts' hashes and provenance, and establish a repeatable release manifest/download path before publishing additional bundles.

## 5. Consolidate only where another consumer justifies it

Review policy bundle metadata and serializers across export and runtime, building on `robot_contracts`. Extract reusable network/controller helpers once their shared contract is clear. Keep simulator-specific models and task-specific observations explicit. Revisit splitting the Unitree simulator bridge out of runtime when another consumer needs it.

## 6. Packaging, CI, and distribution

Add CI jobs per environment and a shared-contract compatibility job. Decide first-party licensing and internal/external distribution conventions, retaining upstream notices and asset provenance. Define deployment containers under `robots/go2/deployments` once target hardware, native libraries, and model-delivery requirements are agreed. A later dedicated simulator package or uv workspace can follow evidence of useful dependency alignment.

V6, ball, and rough-terrain experiments can be selectively ported from the original repositories if needed. Their absence is a deliberate scope choice, not missing migration work.
