# Go2 motion authoring

This local Linux prototype authors sparse Go2 poses and generates kinematic reference samples. It does not simulate dynamics, enforce balance, avoid collisions, or certify hardware commands.

## Start

From the repository root:

```sh
uv sync --locked --python 3.12
uv run robot-animator examples/territory_marking.json
```

Open the local URL printed by Viser. Omit the JSON path for a new standing clip. Restart an already-running editor to load code updates. Orbit, pan, and zoom in the scene as needed.

## Author first, generate when ready

The editor opens in **source key** mode. Select a key or use **Previous key** and **Next key** to step through authored poses. This shows the stored pose immediately, including when the preview is dirty. It is separate from contact-corrected, timed playback.

Add, update, delete, duplicate, retime, or change contact intent as often as needed. Those changes mark the generated preview dirty without rebuilding it. JSON save remains available. **Key name** and **Rename key** change the selected key's unique name, support undo/redo, and preserve a ready numerical preview.

Choose **Generate preview** when ready. The editor pauses during this single rebuild, then enables time-based scrub, **Play**, **Start**, **Repeat**, sample-based editing, and **Export cached NPZ**. These all use the same current cache. Dirty or failed previews cannot be scrubbed, played, or exported; continue authoring source keys or generate again. Selecting a source key always returns to its raw authored pose. The status distinguishes source poses from generated samples and reports the actual generated timestamp and residuals.

## Pose editing and pins

Select a key and choose **Begin edit selected key**. Choose a foot and move its visible gizmo or enter **Foot X/Y/Z**. A grounded foot stays at the saved floor height but can slide; clear **Selected foot grounded** to lift it. **IK scope** offers `selected_leg` (trunk and other legs fixed) or `whole_body`. Trunk position/orientation targets always use whole-body solving. The direct joint sliders change one bounded joint without IK; **Solve contacts** attempts the current constraints afterward.

**Pinned at this key** captures the selected foot's current world position. The anchor is saved with that key and restored when you edit it again. Grounding remains independent: a foot can be grounded and pinned, or pinned in the air. Release a pin before moving that foot's target. Pins constrain only the exact key timestamp when generating; they never pin feet between keys, even when both endpoint keys have pins.

Diagnostics distinguish achieved target satisfaction from numerical optimizer convergence. Conflicting or unreachable requests retain bounded achieved poses and report residuals; solver failure does not prove mathematical infeasibility. Committing unmet ground or pin targets is allowed with a warning, and saved pin anchors remain the requested positions.

Finish with **Update selected key**, **Commit add at time**, or **Cancel edit**. Edits remain separate from the source until committed. Navigation stays disabled during an open edit so it cannot be discarded accidentally. Editing a generated scrubbed sample starts a new key with no pin anchors.

## Keys and timing

Use numeric key times and outgoing `linear`/`smoothstep` transitions. Times must be finite, nonnegative, and unique. The zero-time key is protected. **Undo** and **Redo** cover committed changes.

**Duplicate key** copies the pose, grounded intent, pin anchors, and transition. Its suggested time is one sampling interval after the source key (0.02 seconds at 50 Hz), skipping occupied times without moving any other keys. Edit **Duplicate at time (s)** before duplicating if you want a longer hold. Identical poses at different times make a hold.

## Recreate the demo structure

Start a blank clip with `uv run robot-animator`. Its standing key is at zero.

1. Begin editing the standing key. Request trunk position near `[0, -0.03, 0.295]` and WXYZ `[1.00, 0.04, 0, 0]` (normalized by the UI to about 4.6° roll), then **Solve trunk target**. Commit add at `0.7` for preparation.
2. Edit the new key, select `RL`, clear grounded intent, keep `whole_body`, and request foot XYZ near `[-0.20, 0.22, 0.15]`. Inspect the achieved pose and residuals, then commit add at `1.4`.
3. Duplicate the lifted key at `2.4` for the hold. Duplicate the standing key at `3.5` for the return. Rename keys as desired.
4. Choose transitions, for example smoothstep on stand/preparation/lift and linear on hold. Step through source keys, adjust poses/timing, and undo as needed; none of these edits triggers generation.
5. **Generate preview**, play or scrub the sequence, inspect ground/pin diagnostics, then save JSON and export NPZ.

The supplied demo's lift used combined foot/trunk targets; sequential UI edits can produce a comparable gesture without identical numerical values. Whole-body correction can move the trunk, so judge the achieved pose and diagnostics.

## Files and headless use

**Local files** saves/loads editable JSON and exports the current generated cache. Paths refer to the machine running the editor. Loading starts a dirty source clip; generate when ready. A malformed load reports an error without replacing the open clip. Old JSON clips without pin anchors still load normally.

For a browser-free export:

```sh
mkdir -p outputs
uv run robot-animator-export examples/territory_marking.json outputs/territory_marking.npz
```

JSON stores poses, grounded intent, per-key pin anchors, timing, transitions, and the fixed floor. NPZ stores dense achieved poses and ground/pin diagnostics; see [file formats](formats.md). Generated personal files may go in ignored `outputs/`.

Personal authored animations live in ignored `artifacts/`; the included demo stays in `examples/`. Send the [external data handoff](external-data-handoff.md) alongside JSON/NPZ files for downstream training or playback agents.

Validation used software WebGL, which can be slow; a Linux browser may use hardware acceleration. Viser text inputs have visible labels but omit accessible textbox names in this version. Generation remains synchronous when explicitly requested.
