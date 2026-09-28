# First-pass decisions

These decisions incorporate the user's review of the original proposal and define the initial migration scope.

| Decision | Reason / consequence |
| --- | --- |
| Integrate first-party code directly in one Git repository | The goal is shared ownership of a pipeline, not four first-party submodules. |
| Use domain directories independently of Python package names | Humans can navigate by robot, simulator, and tool while existing imports remain compatible. |
| Keep three separately locked application environments initially | Preserve dependency behavior during the move. Investigate MuJoCo alignment later; do not assume all existing version differences are necessary. |
| Extract `robot_contracts` for shared IO/data semantics | Motion loading/saving, reference types, and policy configuration cross package boundaries. No package named `types` is introduced. |
| Extract `go2_description` for raw geometry and identity | Training and animator had identical raw XML and meshes. Simulator overlays retain their current owners. |
| Keep baseline, stand, posture/V5, marking, and animator | Make the first release basic and usable. V6 is a dead end for now; ball and rough experiments also stay in the original repositories. A V4 helper remains an internal dependency of V5, without a public V4 task. |
| Import training and deployment from the marking worktrees | Those contain later marking implementation and controller/simulator fixes. The original repositories remain available for history. |
| Preserve existing physics during the import | Organization alone cannot establish a new validated physical baseline. Record the mismatch and prioritize reconciliation. |
| Preserve the supported marking clip restriction | Generic animation policy playback is an explicit follow-up, requiring a defined contract and validation. |
| Keep containers as future work | No new deployment functionality is required in this organizational pass. |
| Consolidate identical policy transfer scripts | One maintained copy under `tools/policy_artifacts`. Migration does not require a Hugging Face upload. |

The inspection baseline identifies training worktree `d915ab8d43feb972ecfd157b582d87ff93f44262` and deployment worktree `bf3f22098882a7b97b8c779974bcc6cdafeb3200`. See [source inventory](source-inventory.json) for the other source revisions and hashes. These are provenance anchors; migration edits are maintained in this repository.

The initial proposal remains available as an inspection record. Its recommendations to preserve all experimental tasks and avoid future physics consolidation are superseded by the narrower first-pass scope and the explicit cleanup goals above.

## Inherited observation bug corrected during validation

An independent cross-environment ABI check exposed an existing error in deployment quaternion inverse rotation. The old expression subtracted the double-cross term; inverse rotation requires adding it. For a 180-degree X rotation, the old code produced gravity `[0, 0, -3]` instead of `[0, 0, 1]`. The runtime now uses `v - 2*w*cross(q_xyz, v) + 2*cross(q_xyz, cross(q_xyz, v))`.

This is an intentional behavior correction, not a relocation-only change. Seven known-rotation regression cases, unchanged-tolerance training/runtime parity, and corrected-runtime DDS simulation passed. The physical robot has not been contacted; this release's observations must be revalidated on hardware. See [validation](validation/first-pass.md).
