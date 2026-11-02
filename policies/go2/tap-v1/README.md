# Selected Go2 tap policy v1

This is the selected cyclic front-right tap policy, exposed as `--action tap`.
Checkpoint: `model_2200.pt`, run `2026-10-31_18-36-50_tap-range040-robust-cpu-seed79`.
The model and reference are byte-identical to the selected experimental export;
only the deployment action name changed. Provenance records the original name
and hashes. Earlier experimental policies remain local and are not catalog entries.

The policy prepares once, repeats the authored tap, and returns once. It defaults
to 10 taps (10.35 seconds); `--action-cycles N` selects a bounded count. Training
sampled 3–10 taps; one-tap and graceful-stop deployment simulations also passed.
Counts above 10 are unvalidated. The correction scale is 0.40 radians.

The original JSON evaluation reports are preserved in `evaluation/`, including
any historical action name and test counts. Their hashes are recorded in
`provenance.json`; they are evidence from the original run, not new measurements.
Five ten-tap deployment-simulator trials completed; all 79 native sensitivity
episodes completed, but the strict 2 cm native support-drift target was not met.
Hardware remains unvalidated. The local video and training/checkpoint files are
not part of this inference bundle.

See [runtime usage](../../../robots/go2/runtime/README.md#named-actions-and-tap)
and the [reference-policy contract](../../../docs/contracts/reference-policy-v1.md).
