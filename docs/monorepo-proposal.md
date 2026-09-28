# Go2 monorepo: inspection and organization proposal

Prepared 2026-09-25. Status: proposal for discussion, not an implemented migration.

Historical inspection record. The 2026-09-28 [decisions](decisions.md) supersede its scope recommendations; see the [first-pass validation report](validation/first-pass.md) for the implementation delivered after user review.

## Recommendation

Create one Git repository organized by responsibility, with first-party source integrated directly into it. Initially preserve **three independently locked uv environments: training, deployment, and animation authoring**. Share small libraries through editable in-repository path dependencies. Reconsider a single uv workspace after dependency compatibility has been demonstrated separately from the migration.

Your proposed domain-oriented organization is a good fit. I would add explicit homes for training workflows, evaluation, motion datasets, policy artifacts, and documentation. I would also distinguish a directory used for navigation from a Python distribution: every folder does not need its own package.

The first release should preserve existing imports, task IDs, policy formats, physics, and CLI behavior while reorganizing ownership and removing the clearest duplication. A multi-robot framework, generalized animation player, new training methods, and new deployment containers are beyond this first pass.

The most consequential findings are:

1. **The marking demo contains the newest training and deployment code.** Its parent is not a Git repository; two worktrees contain committed additions and simulator/controller fixes. Importing only the original two repositories would lose them.
2. **A single workspace cannot preserve the currently declared dependency requirements.** MJLab requires MuJoCo `~=3.11.0`; animator requires `>=3.13.0`. Deployment currently locks MuJoCo `3.12.0` as a third baseline.
3. **There is proven duplication worth removing.** The two Hugging Face transfer scripts are identical. The training and animator Go2 XML and meshes are identical; their Python asset adapters are not.
4. **Common robot identity does not imply common physics or policy semantics.** Training applies contact and actuator overlays, deployment uses a different model path, and V5, V6, and marking have different observation contracts.
5. **Colleague usability depends on artifacts and paths as much as source layout.** Some tasks refer to ignored local checkpoints, some tests assume sibling worktrees, and animator assets currently depend on a source-checkout path.

## 1. What was inspected and what remains unverified

I inspected Git status/history, tracked-file inventories, manifests and lockfiles, upstream pins, task registration, selected task and architecture implementations, policy export/load code, motion serialization and resampling, simulator adapters, tests, runbooks, and recorded validation evidence. I compared duplicated scripts and robot assets byte-for-byte.

This was a source/documentation audit. I did not run training, launch simulation, contact the robot, access credentials, upload artifacts, rebuild environments, or rerun the test suites. Test counts and behavior results below are explicitly historical evidence from the inspected records, not new acceptance results. The only new files are this planning repository's documentation.

The supplied `robot_animatior/` spelling resolves in practice to the existing `robot_animator/` directory.

### Source baselines

| Source | Inspected revision | State and migration implication |
| --- | --- | --- |
| `dog_training/` | `ac5d1c272f2fe507366165b6cb2d695e0d94cc72` | Modified `.gitignore`, untracked `.vscode/`; preserve these local changes separately. |
| `go2-rl-skills-v1/` | `1acaf4d6599434008eb9409ead4eebe384b3bc55` | Untracked `.vscode/`; otherwise clean first-party tracked tree. |
| `go2-marking-demo/` | No Git repository | Coordination documents and artifacts sit outside its two Git worktrees. These require an explicit import decision. |
| `go2-marking-demo/worktrees/training/` | `d915ab8d43feb972ecfd157b582d87ff93f44262` | Clean; extends the original training revision with marking implementation, data, export, evaluation, and evidence. |
| `go2-marking-demo/worktrees/deployment/` | `bf3f22098882a7b97b8c779974bcc6cdafeb3200` | Clean; extends deployment with animation supervision, simulator PD correction, and state-stream handling. |
| `robot_animator/` | `431f74d9079d89beab21a592c748345afc0b74bb` | Clean tracked tree; personal clips also exist in ignored `artifacts/`. |

Use the marking worktree revisions as the proposed import baselines for training and deployment. Retain the original revisions in provenance and preserve the original checkouts. This is a recommendation based on their committed ancestry and contents, not a claim that all newer behavior was tested on hardware.

Tracked regular-file sizes, excluding upstream submodules, are approximately 33.3 MiB for the marking training tree, 5.8 MiB for marking deployment, and 27.8 MiB for animator. Meshes account for much of the duplication. These numbers exclude ignored logs, environments, and personal data.

## 2. Understanding of the existing code

### 2.1 Deployment: `dog_training`

This is already a small uv workspace. Its root distribution mainly coordinates installation; substantive code lives in `packages/dog_training_deploy/src/dog_training_deploy/`.

| Area | Existing responsibilities |
| --- | --- |
| `config.py`, `dds.py` | Channel/domain/interface selection, DDS initialization, native CycloneDDS compatibility checks. |
| `go2/posture_runtime.py` | TorchScript loading, metadata fallback, device selection, command limits, observation building, joint mapping, action conversion. |
| `go2/policy_config.py`, `policy_registry.py` | Strict policy configuration and named V5/V6 observation/action adapters. |
| `go2/hardware.py` | Go2 sport/AI release, takeover, low-level command construction, and damp-on-exit behavior. |
| `cli/` | State monitoring, inference dry run, policy controller, keyboard input, MuJoCo launcher. |
| `sim.py` | Unitree simulator discovery, scene generation, bridge configuration; extended in marking branch with per-step PD and simulated ticks. |
| `scripts/` | Standalone V5 export, Hugging Face bundle transfer, native CycloneDDS setup. |

The working loop is `LowState → observation adapter → TorchScript actor → joint target adapter → LowCmd`. Keyboard teleoperation supplies six values: forward velocity, lateral velocity, yaw rate, pitch, roll, and height offset. The simulator and hardware use the same transport-facing controller path.

Deployment intentionally does not import MJLab or the training project. Preserve this separation even when the source lives in one repository. Loading an exported policy should not require the training framework, W&B, or animator UI.

Important constraints already encoded in the project:

- CycloneDDS `0.10.2` is part of the validated hardware setup. Existing documents report that a newer version disrupted the robot sport stack; runtime guards enforce the older native library.
- Unitree SDK is an editable path dependency because the current regular installation omits native CRC resources used by the controller.
- `pygame` is required by the current Unitree bridge; MuJoCo is a direct deployment dependency today.
- Simulation normally uses domain `1` on `lo`; hardware uses domain `0` and an explicit robot-facing NIC.
- Startup has known limitations: no general interpolate-from-current-pose stand-up routine. Moving files must not imply these have been solved.

The present implementation is a Python controller communicating with a Go2 over DDS. The code does not, by itself, establish whether the colleague-facing deployment target should be the robot's onboard computer or an external control computer. No first-party Dockerfile or deployment-container configuration was found in the tracked source inventories.

Source references: [runtime](../../dog_training/packages/dog_training_deploy/src/dog_training_deploy/go2/posture_runtime.py), [DDS guard](../../dog_training/packages/dog_training_deploy/src/dog_training_deploy/dds.py), [package manifest](../../dog_training/packages/dog_training_deploy/pyproject.toml).

### 2.2 Training: `go2-rl-skills-v1`

This is project-owned Go2 work on top of pinned MJLab, MuJoCo-Warp, and RSL-RL. It is more than a collection of training launchers.

| Area | Existing responsibilities |
| --- | --- |
| `task_families/locomotion/` | Environment factory, commands, rewards, observations, termination/curriculum terms, Go2 configuration, runner support. |
| `tasks/go2/velocity_flat.py`, `stand_from_scratch.py`, `rough_from_scratch.py` | Baseline and worked-example task definitions. |
| `posture_flat.py`, `posture_terms.py` | Six-command posture/locomotion tasks, including V4, V5, V6, and teacher configurations. |
| `v6_*.py` | History adapter architecture, privileged teacher, domain-randomization signals, history collection, distillation and online-distillation helpers. |
| `ball_chase*.py`, `frozen_posture_action.py`, `front_camera_frustum.py` | Ball pursuit, acquire/place/push/dribble variants and hierarchical use of a frozen locomotion policy. |
| `hybrid_supervisor.py` | Higher-level behavior switching for ball-related experiments. |
| `policy_bundle.py`, `policy_inspector.py`, `scripts/` | Export, inspection, evaluation, perturbation studies, rendering, teleoperation, and launch workflows. |
| `assets/` | Locally vendored Go2 model/meshes, robot configuration, ball asset. |

Task discovery uses the `mjlab.tasks` Python entry-point group and explicit registration. Keep existing `Go2RLSkills-*` task IDs initially: saved configurations, run instructions, and evaluation scripts refer to them.

V6 illustrates why architecture definitions should not all move to `common/controls`. Its actor subclasses RSL-RL's model classes, has a 50-dimensional current frame plus 15 historical frames, and learns a 16-dimensional adaptation latent. Teacher supervision and auxiliary heads are training concerns. The deployment contract is the exported actor and its observation ABI, not its training inheritance hierarchy.

Training's README identifies baseline, posture, and stand-from-scratch as the strongest onboarding paths and rough terrain as less mature. Ball and V6 experiments should remain available, with their prerequisites and maturity recorded. Deleting older variants because they look redundant would remove experimental provenance and potentially break saved workflows.

Source references: [task registry](../../go2-rl-skills-v1/src/go2_rl_skills_v1/tasks/registry.py), [V6 actor](../../go2-rl-skills-v1/src/go2_rl_skills_v1/tasks/go2/v6_actor.py), [history semantics](../../go2-rl-skills-v1/src/go2_rl_skills_v1/tasks/go2/v6_history.py), [asset provenance](../../go2-rl-skills-v1/docs/provenance/go2-asset.md).

### 2.3 Marking: a cross-pipeline feature, not a fourth runtime package

The marking coordination directory combines two branches of the preceding projects. Its functionality belongs in the corresponding monorepo layers:

- **Data:** a frozen animator-authored JSON/NPZ pair and source provenance.
- **Training:** reference loading/resampling, a 56-dimensional observation ABI, residual joint-position actions, nominal and robust MJLab tasks, evaluation, and TorchScript export.
- **Deployment:** a bundle loader, animation runtime, keyboard events, and the `WALK → RAMP_TO_ZERO → SETTLE → ANIMATE → RETURN → WALK` supervisor.
- **Simulator integration:** per-physics-step PD feedback, simulation-time scheduling, duplicate-state handling, and pause/reset recovery.
- **Documentation:** the experiment specification, contracts, evaluation results, failure investigation, and runbook.

The trained marking controller adds bounded corrections to a reference joint trajectory. It is not merely direct replay of animator poses. Its exported bundle contains `model.ts`, `policy.yaml`, `metadata.json`, `reference.npz`, and `provenance.json`.

The deployment loader deliberately checks an exact reference SHA-256, source duration, joint names, gains, limits, action scale, and timing. It supports this particular marking clip; treating it as a generic animation playback service would add functionality beyond the requested migration.

The latest simulator correction is especially important to retain. Recorded investigation found that the vendor bridge held torque between 50 Hz command callbacks, whereas the desired PD calculation needed fresh joint feedback at each 5 ms physics step. The project-owned adapter fixes that without patching vendor source. The accompanying controller changes use simulated milliseconds and cancel interrupted behavior on reset.

Existing evidence, as recorded rather than rerun here:

| Evidence | What it supports | Limit |
| --- | --- | --- |
| Final checkpoint evaluation | 20/20 native CPU nominal episodes and 24/24 prescribed disturbance cases completed without falls. | Bounded simulation result; qualitative motion approval not established by that report. |
| In-process deployment probe | Walking adapter, marking actor, and supervisor completed the sequence. | Did not exercise the actual asynchronous DDS bridge. |
| Corrected bridge follow-up | 37 deployment tests passed; one actual headless DDS standstill-entry sequence completed, followed by pause/reset handling. | GUI stress testing, moving-walk entry over DDS, and physical robot acceptance remained outside that evidence. |

Source references: [runbook](../../go2-marking-demo/worktrees/training/docs/marking/runbook.md), [final evaluation review](../../go2-marking-demo/worktrees/training/docs/marking/evaluation-1499-review.md), [interactive failure review](../../go2-marking-demo/worktrees/training/docs/marking/interactive-failure-review.md), [animation loader](../../go2-marking-demo/worktrees/deployment/packages/dog_training_deploy/src/dog_training_deploy/go2/animation_runtime.py).

### 2.4 Animator: `robot_animator`

This is a CPU kinematics and motion-authoring tool using MuJoCo model loading/FK, bounded SciPy IK, NumPy data, and Viser UI. It already separates most concerns sensibly:

- `motion.py`: poses, sparse clips, dense trajectories, conventions, validation, interpolation.
- `robot.py`: Go2 model loading, joint order and limits, forward kinematics, spherical-foot geometry.
- `ik.py`, `trajectory.py`: pose solving, deterministic contact correction, sample generation.
- `serialization.py`: editable JSON and dense NPZ.
- `session.py`: edit buffer, history, cached results and invalidation.
- `app.py`, `ui.py`, `scene.py`: application and viewer behavior.
- `headless.py`: JSON-to-NPZ export without the browser.

The editable JSON is the source document; the generated NPZ is the achieved reference used by consumers. Preview and export share generated samples. The tool does not establish dynamic balance or physical trackability.

The contracts are useful existing integration boundaries. They specify WXYZ quaternions, named joint/foot orders, metres/radians/seconds, irregular timestamps that include exact keys, and separate desired contact flags from achieved residuals. Pin anchors apply at exact key times rather than persisting over intervals. These semantics must survive consolidation.

Although the name is robot-neutral, the implementation is currently Go2-specific: canonical names and `robot_id` validation live in its motion layer, and the model loader has one Go2 path. A shared motion library can preserve this existing restriction without pretending to support additional robots yet.

Packaging issue: `robot.py` finds assets through `Path(__file__).resolve().parents[2]`, while the wheel configuration includes `src/robot_animator`. A checkout works, but the current manifest does not arrange for those root-level assets to accompany a standalone wheel. Relocation should address resource lookup and packaging if installed-package/container use is part of the first release.

Source references: [architecture](../../robot_animator/docs/architecture.md), [external data handoff](../../robot_animator/docs/user/external-data-handoff.md), [robot loader](../../robot_animator/src/robot_animator/robot.py).

## 3. The pipeline and the contracts worth preserving

```mermaid
flowchart LR
    A[Animator: editable JSON] --> B[Generated reference NPZ]
    B --> C[MJLab task and reference tracking]
    D[Task config and actor architecture] --> C
    C --> E[Checkpoint and saved training config]
    E --> F[Evaluate and export]
    F --> G[TorchScript policy bundle]
    G --> H[Go2 runtime and supervisor]
    H --> I[Unitree DDS]
    I --> J[MuJoCo bridge or Go2 hardware]
```

Locomotion and ball tasks enter at task definition without requiring animator data. Evaluation also consumes reference data and recorded rollout results. Repository integration should preserve these alternative entry paths.

| Contract | Current semantics to keep |
| --- | --- |
| Motion format v1 | JSON editing source; achieved NPZ reference; named joints; WXYZ; actual timestamps; contact/pin diagnostics. Legacy NPZ may omit both pin arrays. |
| Go2 identity | Policy order FL/FR/RL/RR; Unitree motor index mapping `(3,4,5,0,1,2,9,10,11,6,7,8)`. |
| V5 posture | 50 observation values, six commands, 12 actions; optional TorchScript metadata sidecar. |
| V6 posture | 800 observation values: current 50 plus 15×50 history; preserve history initialization, ordering, updates, and reset behavior. |
| Marking v1 | 56 observations, 12 residual actions; 0.25 correction scale; 20 ms policy interval; frozen clip and metadata. |
| Policy packaging | Posture YAML has exactly three allowed fields; marking YAML has five. Do not force one loader/schema onto both during reorganization. |
| Simulator actuation | Recompute PD using current integration state each physics step; retain separate policy cadence and simulation clock. |

Sharing the schema and testing numerical equivalence is often more useful than making every consumer execute the same implementation. Training needs batched GPU tensors; export/reference tooling uses NumPy; hardware adapters consume DDS messages. Common code should not erase those boundaries.

## 4. Dependency organization: compare the practical options

### Existing constraints

| Environment | Python declaration | Relevant dependency baseline |
| --- | --- | --- |
| Training | `>=3.11`; MJLab `<3.14` | MuJoCo and MuJoCo-Warp 3.11.0, MJLab 1.6.0 at pinned commit, RSL-RL 5.4.2, Torch 2.7.1 CPU/CUDA variants. Marking lock has W&B 0.28.2; original lock has 0.25.1. |
| Deployment | `>=3.11,<3.13` | MuJoCo 3.12.0 in lock, Torch 2.7.1 with cu128 source on non-macOS, CycloneDDS 0.10.2 and editable Unitree SDK. |
| Animator | `>=3.12` | MuJoCo `>=3.13.0`, NumPy `>=2.5.3`, SciPy `>=1.18.1`, Viser `>=1.1.0`. |

Python 3.12 is the common declared choice, but common Python does not make the MuJoCo constraints compatible. Lockfiles may contain multiple marker-selected variants; the inventory records those without assuming each is installed on every platform.

uv workspaces share one lockfile and resolve members together. Selecting a package for execution does not resolve conflicting member requirements independently. uv's documentation recommends path dependencies for projects with incompatible requirements or independent environments. See [uv workspaces](https://docs.astral.sh/uv/concepts/projects/workspaces/).

| Option | Advantages | Costs and risks | Assessment |
| --- | --- | --- | --- |
| **A. One root uv workspace for everything** | One lock, simple member dependencies, one root package-selection workflow. | Current MuJoCo requirements conflict. Requires stack changes or a more elaborate optional-dependency design; upgrades/downgrades demand behavior revalidation. | Good possible destination; poor constraint for a behavior-preserving first pass. |
| **B. One Git repo, independent uv projects with shared path libraries** | Preserves three baselines; shares actual first-party source; supports incremental cleanup; avoids coupling hardware dependencies to the editor. | Three locks and explicit environment-specific commands; shared-library changes must be checked with each consumer. | **Recommended first pass.** |
| **C. Root workspace for a compatible subset, excluded standalone projects for the rest** | Gives workspace convenience where it fits and isolates animator or hardware stacks. | More discovery/root rules; training and deployment still differ in their locked MuJoCo baselines; greater setup explanation. | Reasonable later if a useful compatible subset emerges. |

These are environment choices, independent of directory aesthetics. Option B can still contain a small workspace inside the deployment project if retaining its existing package arrangement reduces migration risk. There should be no umbrella root workspace that accidentally captures all projects.

Use explicit package paths in dependency sources. Do not replace them with undeclared `PYTHONPATH` conventions or runtime `sys.path` modification. Each consuming environment must lock its own dependencies, and fresh-clone checks must prove it installs the monorepo source rather than an old sibling checkout.

Keep Torch CPU/cu128 choices environment-specific. Preserve the existing driver-related Torch pin and W&B API constraint. Review native build prerequisites separately from Python locks. Changing names or moving folders does not justify refreshing the ML stack.

## 5. Source organization proposals

### Layout comparison

| Layout | Example | Benefit | Drawback |
| --- | --- | --- | --- |
| Flat packages | `packages/go2_training`, `packages/go2_runtime`, `packages/robot_animator` | Lowest relocation cost; clear Python distribution boundaries. | Pipeline and robot/simulator ownership are less visible; can resemble the old repos placed side by side. |
| Domain directories | `simulation/go2/mjlab`, `robots/go2/runtime`, `tools/robot_animator` | Closely matches how people look for tasks, hardware code, and tools; grows naturally to other robots. | Needs clear rules distinguishing directories, packages, and workflows. |
| Pipeline applications plus libraries | `apps/train`, `apps/deploy`, `apps/animate`, `packages/*` | Highlights executable workflows and dependency direction. | Robot-specific and simulator-specific ownership is less obvious; generic library names can become catch-all folders. |

I recommend domain directories with explicit package roots and a limited number of distributions.

### Proposed first-release map

```text
go2_training_monorepo/
  README.md
  AGENTS.md                         # concise repo-wide boundaries and commands
  docs/
    architecture.md
    contracts/                      # motion, policy, robot conventions
    workflows/                      # author -> train -> evaluate -> deploy
    migration/                      # source revisions, mapping, compatibility record
    experiments/                    # selected existing notes and results
    archive/                        # historical plans, reviews, agent task records

  common/
    motion/                         # candidate lightweight motion data package
    # controls/ added only for an actual shared controller dependency

  robots/
    go2/
      description/                  # packaged identity, names, raw MJCF/meshes
      policies/                     # versioned policy ABI definitions/docs
      runtime/                      # deploy uv project + dog_training_deploy
      configs/                      # existing policy selections, robot config
      deployments/README.md         # target decision; no new container promised

  simulation/
    go2/
      mjlab/                        # training uv project + go2_rl_skills_v1
      unitree_mujoco/                # project-owned bridge/scene adapter ownership

  training/
    recipes/go2/                    # existing launches and distillation workflows
    # Keep Python architecture helpers with training package in pass one.

  evaluation/
    go2/                            # existing rollout, push, marking evaluation

  tools/
    robot_animator/                  # independent uv project + existing UI/core
    policy_artifacts/               # one copy of pull/push/inspection utilities

  data/
    motions/go2/                    # approved source JSON, frozen NPZ, provenance

  policies/
    go2/                            # shipped bundles or manifests, by artifact decision

  third_party/
    mjlab/
    unitree_sdk2_python/
    unitree_mujoco/
    # unitree_rl_mjlab: reference-only, optional fetch/archive
    # cyclonedds: pinned source/build recipe; outputs ignored

  tests/
    integration/                    # cross-package contracts and pipeline handoffs
  scripts/                          # concise bootstrap/validation convenience commands
  outputs/                          # ignored runs, videos, caches, generated data
```

This is an ownership map, not a requirement to create every directory immediately. In particular, `robots/go2/policies` describes the Go2 software contract, while top-level `policies/go2` stores or identifies generated model artifacts. Their READMEs should make that distinction explicit; alternative names such as `policy_contracts` and `model_bundles` would be clearer if the team prefers them.

Package roots should use `pyproject.toml`, `src/<import_name>/`, and local tests. Retain `dog_training_deploy`, `go2_rl_skills_v1`, and `robot_animator` imports for the first release. Directory names can improve without a simultaneous import/API rename.

### Source-to-destination migration table

Paths below use the marking worktrees as the training/deployment source baselines.

| Existing source | Proposed owner/destination | First-pass treatment |
| --- | --- | --- |
| `worktrees/deployment/packages/dog_training_deploy/` | `robots/go2/runtime/` | Move intact initially, with package tests and CLI names. |
| `worktrees/deployment/.../sim.py` and `cli/mujoco_sim.py` | `simulation/go2/unitree_mujoco/` | Document ownership first; extract only with preserved CLI/import compatibility. |
| `worktrees/training/src/go2_rl_skills_v1/` and `tests/` | `simulation/go2/mjlab/` | Keep one training distribution, including marking and V6 implementations. |
| Training launch/distillation scripts | `training/recipes/go2/` | Repair environment/root assumptions; underlying Python helpers remain in the training package. |
| Training evaluation/rendering scripts | `evaluation/go2/` | Run in the training environment; preserve existing arguments and task selections. |
| `robot_animator/src`, `tests`, `examples` | `tools/robot_animator/` | Preserve tool behavior, examples, and independent environment. |
| Matching training/animator `unitree_go2/xmls/` | `robots/go2/description/` | One packaged raw asset copy; retain framework overlays in their current owners. |
| `worktrees/training/data/marking/` | `data/motions/go2/marking/` | Keep frozen JSON/NPZ and provenance together, with hashes. |
| Deployment `checkpoints/`, training marking bundle | `policies/go2/` or selected artifact storage | Preserve exact approved bundles; update policy paths and eliminate duplicate release copies. |
| Repeated `pull_policy_bundle_from_hf.py`, `push_policy_bundle_to_hf.py` | `tools/policy_artifacts/` | One implementation, with compatibility launchers as needed. |
| Existing setup and active usage docs | `docs/workflows/` and component READMEs | Rewrite commands for the integrated checkout. |
| Experiment records and marking coordination docs | `docs/experiments/`, `docs/archive/`, `docs/contracts/` | Distinguish current contracts from historical decisions/evidence. |
| Existing `3rdparty/` source trees | `third_party/` | Deduplicate matching pins and rewrite install/build/discovery paths together. |

Do not split the existing training package across many new distributions in the first pass. Its task definitions, architecture classes, exporters, and training helpers have real internal coupling. Initially put it under `simulation/go2/mjlab`; put workflow documentation and launch scripts under `training/recipes/go2` and `evaluation/go2`. A later extraction can give reusable architecture/trainer code a dedicated training package when consumers justify it.

Likewise, the proposed `simulation/go2/unitree_mujoco` boundary can initially be documented ownership while `sim.py` remains inside `dog_training_deploy`. Extract it only if preserving imports/CLIs and dependency independence is straightforward. Folder symmetry is not a reason to multiply packages.

### Why I would adjust `common/controls` and `common/types`

Use `common` for demonstrated cross-consumer code with deliberately small dependencies. Do not place all network definitions there: RSL-RL actor subclasses and privileged-teacher machinery belong with training. Go2 observation adapters, motor maps, gains, and behavior supervisors belong with Go2. Pure reusable filters can move once an actual repeated implementation is identified; this audit did not establish a generic filter library worth creating.

A directory called `types` is reasonable, but a top-level Python import package called `types` would shadow the standard library. Prefer a specific distribution/import name such as `robot-motion-data` / `robot_motion_data`. Keep it focused on motion records and serialization, not every miscellaneous dataclass.

Initially, extract only data/validation code that can be used without MuJoCo, SciPy, Torch, DDS, or Viser. Keep solver and trajectory-generation behavior in animator until there is a demonstrated consumer. Because current motion records embed Go2 conventions, either preserve that restriction explicitly or separate those constants into the Go2 description package; do not generalize schemas during the move.

### Intended dependency direction

- Animator can depend on lightweight motion data and Go2 description, plus its own solver/UI stack.
- Training can depend on motion data, Go2 description, Go2 policy contracts, MJLab, and training libraries.
- Deployment can depend on Go2 description/contracts, exported bundles, Torch, and Unitree transport.
- The simulator adapter depends on the deployment transport/model interface and native MuJoCo.
- Shared data/description packages do not import any consuming application.
- Exporters may import training code; the exported bundle and its runtime loader must not require it.

## 6. Consolidation: what to combine and what to preserve

| Candidate | Evidence | Proposed action |
| --- | --- | --- |
| Hugging Face pull/push scripts | Both files are byte-for-byte identical between deployment and training. | Keep one implementation in `tools/policy_artifacts`; retain thin compatibility launchers if needed. Make the existing personal bucket default an explicit onboarding decision. |
| Training/animator robot assets | 17 of 19 inspected files match exactly: raw XML and 16 OBJ meshes. The two differing files are Python adapters. | Store one packaged copy of these raw assets, preserve provenance, update resource lookup. Keep framework configuration separate. |
| Go2 names, joint map, pose/limit constants | Repeated across animator, training ABI, and deployment. | Establish one Go2-owned source for matching identity constants; preserve policy-version-specific values and prove parity before redirecting consumers. |
| Motion schema and reference validation | Animator writes the format; marking reads it; deployment validates a constrained subset. | Share contract definitions and small validation utilities where this reduces drift. Keep frozen marking restrictions and consumer-specific resampling logic explicit. |
| Marking observation/action computation | NumPy ABI, batched training implementation, and Torch deployment adapter implement related arithmetic. | Add cross-consumer parity fixtures first. Avoid routing GPU training through NumPy for cosmetic reuse. |
| Walking observation/history builders | Training and deployment implement the same intended ABI against different state sources. | Centralize dimensions/order documentation and compare synthetic sequences, including reset. Keep environment/DDS access local. |
| Exporters | V5 standalone export, V6 student export, and marking export serve distinct architectures/contracts. | Group and document them; share only demonstrably identical helpers. Preserve their distinct loaders and metadata. |
| Teleoperation | Native training viewer and DDS deployment control have different timing and state ownership. | Retain separate frontends; factor command representation/key interpretation only if semantics match. |
| Supervisors | Ball experiment supervisor and marking transition supervisor solve different problems. | Preserve both in their task/runtime owners. No generic state-machine framework needed. |
| Marking bundle/data copies | Training exports and deployment commits a corresponding bundle; reference also exists in animator artifacts. | Choose one reviewed tracked release location or immutable artifact reference; retain exact bytes and checksums. |
| Experimental task variants | Shared mechanics but different rewards/curricula and historical meaning. | Keep available with maturity labels; do not collapse configurations just because names look similar. |

**Do not merge training and deployment physics.** Identical source XML between animator and training does not imply identical compiled training/deployment models. Training's asset adapter applies foot friction 0.6, `condim=3`, and contact softness overlays; deployment records friction 0.4, `condim=6`, and different solver/contact settings. Preserve the named variants and document the gap. Changing them would invalidate comparisons and exceed organizational cleanup.

## 7. Third-party source, assets, and model artifacts

The request to integrate first-party projects directly does not require eliminating pinned upstream source dependencies. Third-party submodules are one reasonable option; pinned vendored snapshots or a deterministic fetch manifest are alternatives. The first-party applications themselves should not remain submodules.

| Upstream | Inspected pin | Runtime role |
| --- | --- | --- |
| MJLab | `0fb8a681136be94ffc636a3dd423cabb97d91f10` | Training framework; declares version 1.6.0. |
| Unitree SDK2 Python | `65691c8a8bc53b98d3976dba4dbf9d5d20b2e7f5` | Deployment DDS and native CRC resources. |
| Unitree MuJoCo | `4134cb5dc7ff1ba7f484deda48b5274b58694519` | Deployment simulator bridge and robot assets. |
| Unitree RL MJLab | `a3cc612e9a3b13f365608121331e331d9f9dcc48` | Reference/provenance source; not a required installed runtime package. |
| CycloneDDS | Setup script selects tag `0.10.2` | Native source build required by current deployment setup; not a tracked submodule. Record an exact commit in the migration manifest. |

Use one checked-out source per upstream when the pinned revisions match. Keep generated native builds and environments out of Git. Preserve the existing project-owned bridge adapter rather than moving its fix into vendor code.

The checked deployment submodule URLs currently use SSH. For colleague bootstrap, consider HTTPS URLs for public upstreams; this avoids requiring unrelated GitHub SSH setup. No upstream URL was changed in this audit.

Asset provenance needs a small cleanup. Training records the Unitree asset origin; animator's documentation says the exact origin/license was not recorded. The matching bytes connect the two copies, but matching bytes do not establish redistribution terms. Carry upstream notices and document provenance. No first-party license/notice file was found in the tracked inventories; decide the repository's intended internal/external sharing scope before selecting a license.

Artifact policy should distinguish:

- **Reviewed examples and regression fixtures:** small source clips, frozen marking reference, policy configurations and expected outputs.
- **Release bundles:** selected V5/marking models needed for quickstart; optionally a selected V6 release once its location is established.
- **Research outputs:** full checkpoints, videos, rollout datasets, W&B exports, and trial logs, ordinarily stored externally or ignored.
- **Personal data:** animator `artifacts/leg-lift-copy.json` and other local clips, preserved in the old checkout and imported only deliberately.

A first release can reasonably track the existing small example bundles without inventing a model registry. For larger artifacts, choose Git LFS or the existing Hugging Face transfer path with immutable identifiers/checksums. W&B remains experiment tracking. Do not make every teammate depend on a personal account or an ignored local model directory.

## 8. Migration hazards that need explicit handling

1. **Relative paths:** animator's `parents[2]` assets, deployment discovery of `3rdparty`, training repository-relative `logs/rsl_rl/...` defaults, and shell scripts that assume the old repository root.
2. **Skipped cross-repo tests:** marking export tests find `../deployment/packages/...` and skip if absent. Convert these into explicit integration tests so a moved checkout cannot silently skip the important handoff.
3. **Optional checkpoints:** the marking runbook identifies two legacy tests needing ignored V5/V6 checkpoints. Record the prerequisites and separate artifact-dependent checks from self-contained checks; do not report their absence as a full green suite.
4. **Asset installation:** XML/mesh packaging and relative mesh paths must work from the actual supported installation mode, not only the developer's original checkout.
5. **Entrypoints:** preserve `mjlab.tasks` registration, training task IDs, `robot-animator`, `robot-animator-export`, and deployment CLI names during the first release.
6. **Source dependency wiring:** relocating `3rdparty` to `third_party` changes uv path sources, native build paths, simulator discovery, and root commands. Rewrite these together.
7. **Nested upstream workspaces:** MJLab currently participates in training's workspace. A path-source conversion needs a resolution/install probe and an audit of indexes, extras, and root-only uv settings; do not assume copying its manifest preserves every resolution behavior.
8. **Format strictness:** posture and marking loaders intentionally reject unexpected fields. Adding a uniform metadata envelope requires an explicit compatibility design later.
9. **Documentation authority:** marking's parent README/AGENTS include earlier preparation-stage language, while branch runbooks record completed training and later fixes. Publish one current workflow guide and archive historical plans with their dates/status.
10. **Historical agent instructions:** do not blindly combine old model assignments, training permissions, pause rules, and task boards into a new root AGENTS.md. Write concise current ownership/dependency rules and keep historical records as evidence.
11. **Validation claims:** preserve the user's experience that existing code has run on the robot, but identify which exact bundles/revisions were used before labeling the merged release hardware-validated.
12. **Deployment platform:** x86 workstation, robot ARM environment, CUDA availability, SDK native libraries, and container network configuration are not interchangeable. The target must be known before designing `robots/go2/deployments`.

## 9. A first pass that delivers something useful

### Step 1 — Agree the release boundary and capture baselines

Select the source revisions, environment strategy, artifact policy, and primary colleague workflows. Record source commits, upstream pins, source hashes, and any deliberately imported local files. Preserve source checkouts and their unrelated edits.

Suggested quickstart scope: animator editing/export; MJLab baseline/stand/posture construction and short smoke run; V5 policy dry run and DDS simulation; marking example with its evidence and limitations. Preserve ball, rough-terrain, and V6 workflows as advanced material rather than promising every experiment as an equally polished entrypoint.

### Step 2 — Integrate first-party source with behavior unchanged

Import the selected training and deployment worktree snapshots and animator source into the domain layout. Import marking's useful coordination documents as history/current contracts where appropriate. Retain package imports and CLI/task IDs. Adjust only installation wiring, file/resource lookup, and required launch paths.

Start with independent locks and do not opportunistically update dependencies. Produce a mapping of each old entrypoint to its new invocation. No old repository should be needed at runtime after this step.

### Step 3 — Consolidate the low-risk duplication

Unify the identical artifact scripts and matching raw Go2 assets. Establish Go2 identity/contract ownership. Extract the smallest useful shared motion data code only after the baseline works. Use parity fixtures for numerically related NumPy/Torch paths before attempting further consolidation.

If a proposed extraction changes format or behavior, defer it rather than expanding migration scope. A monorepo is already useful with some intentional duplication documented.

### Step 4 — Verify preserved workflows

| Check | Intended evidence |
| --- | --- |
| Fresh isolated installs | Each lock installs from the new tree; no imports or data paths resolve through the old checkouts; no unintended dependency upgrade. |
| Existing unit/numerical suites | Same behaviors pass, with artifact-dependent skips/failures listed explicitly. |
| Animator headless export and UI smoke | Example loads, edits/previews, and exports with preserved schema, timestamps, bounds and contact semantics. |
| Training registration and short forward steps | Existing task IDs are discoverable; representative baseline/posture/marking configurations construct and step. No full retraining required. |
| Export/load parity | Existing V5/V6/marking exports and adapters preserve numerical outputs on fixed inputs and reset/history sequences. |
| Asset/config comparison | Raw hashes and representative compiled-model properties preserve each baseline's masses, gains, actuator limits and contacts. |
| Actual loopback DDS | Existing controller and corrected simulator complete the agreed example with correct cadence, pause/reset behavior and one command publisher. |
| Relocated working directory | Quickstarts work from documented paths without hidden dependence on the original checkout or local ignored logs. |

Hardware operation should remain a separately coordinated acceptance session once the user identifies the previously validated deployment baseline and target machine. It is not necessary to contact the robot to complete the source organization work.

### Step 5 — Make the colleague handoff clear

Write a short root quickstart with the three environment entrypoints, a pipeline guide, a capability/maturity table, artifact acquisition instructions, and a focused root AGENTS.md. Keep detailed experiments and historical validation discoverable without making them the first reading assignment.

First-release completion means: the useful existing workflows are available from one checkout, their dependencies/artifacts are reproducible, the selected checks pass with honest limitations, and colleagues do not need the old directory tree. It does not require an all-in-one virtual environment, new abstractions, or containers.

## 10. Questions to settle before implementation

The first five materially affect the initial migration. The others can use the suggested defaults and be refined during review.

| Priority | Question | Suggested starting position |
| --- | --- | --- |
| 1 | Which exact deployment revision and policy bundles have you tested on the physical Go2, including whether the marking branch was ever tested there after the recorded follow-up? | Import newer fixes, but retain an explicit hardware-baseline record and distinguish marking simulation evidence. |
| 2 | Are three uv environments acceptable for the initial release, or is one workspace a hard requirement even if it requires stack revalidation? | Three independently locked projects with shared source packages. |
| 3 | What should a colleague be able to run on day one, and on what OS/GPU? | Linux/Python 3.12; CPU animator; documented CPU/CUDA training choices; local V5 DDS quickstart. |
| 4 | Which model bundles and clips may ship in Git, and where should larger artifacts live under team ownership? | Include approved small examples; preserve frozen marking data; move external destinations away from implicit personal defaults. |
| 5 | Does “deployment” mean an external computer controlling Go2, onboard execution, or both? Are containers required now? | Preserve the existing DDS runtime; defer new containers until the target is concrete. |
| 6 | Do you want original Git histories imported, or a clean initial snapshot with full provenance? | A clean snapshot is simpler; preserve old repos and a source manifest. History-preserving import is possible if blame/bisect continuity matters. |
| 7 | Which experimental task families should be featured, supported as advanced workflows, or archived? | Keep all source initially; feature baseline, stand, posture, animator and the bounded marking demo. |
| 8 | Are third-party submodules acceptable, or should all upstream dependencies use pinned snapshots/fetch recipes? | First-party source integrated directly; upstream-only submodules or explicit pins are acceptable. |
| 9 | Should imports/CLI names be renamed in the first release? | Retain current names; improve directory organization and documentation first. |
| 10 | Which personal animator files should become shared examples? | Use the already-frozen marking data and checked-in territory demo; leave unrelated personal clips untouched. |
| 11 | Is sharing initially internal only, and what license/provenance conventions does the team require? | Record upstream origins/notices and settle first-party license before broader distribution. |
| 12 | How should human/agent ownership and reviews work? | Root dependency rules plus local commands; contract changes reviewed across consumers, with no inherited blanket permissions from old task boards. |

## 11. Decisions I would defer

Defer a robot plugin system, generic behavior graph, universal policy-bundle schema, new ONNX/C++ runtime, asset conversion framework, mandatory model registry, distributed training orchestration, new sim-to-real tuning, and multi-robot support implementation. Reserve sensible homes for these without building them now.

The next implementation plan should follow the selected release boundary and dependency approach. The source audit supports a useful first release through integration, small extractions, path repairs, and preserved validation—not a rewrite.
