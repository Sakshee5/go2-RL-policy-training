# Shared data types

`robot-types` exposes `robot_types`: motion records, JSON/NPZ serialization, reference interpolation, and policy configuration. Application modules also expose these through their existing import locations.

Keep shared schema and IO semantics here; robot control, neural inference, and simulator behavior belong to their owners. Changes need checks in animator, training, and deployment consumers.

See [motion format](../../docs/contracts/motion-v1.md), [marking contract](../../docs/contracts/marking-v1.md), and [architecture](../../docs/architecture.md).
