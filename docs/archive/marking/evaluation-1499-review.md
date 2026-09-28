# Marking checkpoint 1499 CPU evaluation review

Evaluated final nominal `model_1499.pt` from
`2026-09-11_13-02-34_marking-nominal-v1` using its matching
`params/agent.yaml`. The native CPU MuJoCo evaluator ran 20 full nominal
episodes and 24 held-out finite-force cases: 5 N and 10 N for 0.10 s at source
phases 0.25, 0.50, and 0.75 in +/-X and +/-Y. This evaluation did not launch
training or send hardware commands.

Artifacts are
`logs/marking-launches/20260911T170229Z/evaluation-1499.json` and the adjacent
`evaluation-1499.log`.

| Set | Episodes | Completed | Falls / rejected | Completion rate |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 20 | 20 | 0 | 1.00 |
| Disturbed | 24 | 24 | 0 | 1.00 |

There were no NaNs or hard-limit excursions. All 24 requested force cases were
actually delivered: each records 0.10 s applied duration, with 0.5 N*s for 5 N
and 1.0 N*s for 10 N. The result therefore provides bounded simulator evidence
for these particular force cases.

Nominal / disturbed aggregate diagnostics were: roll RMSE 0.0150 / 0.0153 rad,
rear-left joint RMSE 0.0156 / 0.0156 rad, clearance ratio 0.9936 / 0.9937,
height RMSE 0.00737 / 0.00742 m, support-slip RMS 0.0988 / 0.0996 m/s, XY drift
0.0543 / 0.0567 m, return stance joint RMSE 0.1890 / 0.1880 rad, return gyro
norm 0.0318 / 0.0345 rad/s, return joint-speed RMS 0.0514 / 0.0526 rad/s, and
effort saturation fraction 0.0 in both sets. The return-stance joint metric is
above the earlier 0.12-rad diagnostic target; numerical fidelity remains
diagnostic rather than an acceptance gate under the clarified contract.

Compared with checkpoint 300, completion improved from 18/20 nominal and 17/24
disturbed to 20/20 and 24/24. Checkpoint 300 had two nominal falls and seven
disturbed falls, whereas checkpoint 1499 had none. Roll/joint/height tracking,
slip, and drift also improved materially; its return-state metrics are now
finite instead of the failed-episode sentinel values present in the checkpoint
300 aggregate.

This is whole-episode CPU simulator evidence only. No rendered motion was
reviewed in this task, so recognizable roll, leg lift/shake, and recovery intent
remain pending qualitative review with the user.
