# Shared data types

`robot-types` exposes `robot_types`: motion records, JSON/NPZ serialization, reference interpolation, policy configuration, and named reference-policy playback/validation. Reference-policy consumers import these contracts directly from `robot_types`.

Keep shared schema and IO semantics here; robot control, neural inference, and simulator behavior belong to their owners. Changes need checks in animator, training, and deployment consumers.

See [motion format](../../docs/contracts/motion-v1.md), [marking contract](../../docs/contracts/marking-v1.md), [named action contract](../../docs/contracts/reference-policy-v1.md), and [architecture](../../docs/architecture.md).
