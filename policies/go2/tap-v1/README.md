# Go2 tap v1

Selected cyclic front-right tap policy, exposed as `--action tap`. It prepares
once, repeats the tap, and returns once. Default: 10 taps (10.35 seconds);
`--action-cycles N` selects the count. Counts above 10 are unvalidated.

Checkpoint identity and hashes are in [provenance](provenance.json).
Original [evaluation reports](evaluation/readiness.json) cover deployment simulation,
one-tap playback, and graceful stopping. The strict 2 cm native support-drift
target was not met; hardware remains unvalidated. Reports retain their original
experimental action name and measurements.

See [runtime usage](../../../robots/go2/runtime/README.md#named-actions)
and the [policy contract](../../../docs/contracts/reference-policy-v1.md).
