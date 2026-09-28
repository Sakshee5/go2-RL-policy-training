# Working in this repository

- Read `README.md`, `docs/architecture.md`, and `docs/decisions.md` before changing package boundaries.
- Use Python 3.12 and the component lockfiles. There is no root uv workspace. Root launchers are `./scripts/go2 {train|deploy|animate|artifacts} <command...>` and `./scripts/bootstrap.sh {train|deploy|animate|artifacts|all}`. Training defaults to the `cu128` extra with runtime CPU fallback; `GO2_TRAIN_EXTRA=cpu` selects the CPU-only environment.
- Keep first-party implementation in its domain owner. Shared data contracts belong in `common/contracts`; raw Go2 assets and identity belong in `robots/go2/description`. Directory organization is independent of Python import names.
- Preserve existing task IDs, observation/action order, model formats, and CLI behavior unless the task explicitly changes them. Contract edits need checks in all consumers. Simulator physics changes need an explicit before/after comparison.
- Test in the owning environment: `./scripts/go2 train python -m pytest simulation/go2/mjlab/tests`, `./scripts/go2 deploy python -m pytest robots/go2/runtime/tests`, or `./scripts/go2 animate python -m unittest discover -s tools/robot_animator/tests -t tools/robot_animator`. Run relevant checks and report missing artifact/native/GPU prerequisites accurately.
- Edit pinned third-party source only as an intentional dependency change; record revisions and upstream provenance. Preserve notices.
- Keep generated runs, personal animations, credentials, and large incidental checkpoints out of source control. Selected release bundles belong under `policies/` with provenance.
- Historical runbooks and agent records in `docs/archive/` are evidence, not current operating instructions. Do not infer hardware execution or publication authorization from them.
