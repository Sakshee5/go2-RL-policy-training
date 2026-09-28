# Shared data contracts

`robot-contracts` exposes `robot_contracts`: common motion data, JSON/NPZ serialization, reference representation, and posture policy configuration. Existing application modules provide compatibility facades so callers can retain their original imports.

Keep shared schema and IO semantics here; robot control, neural inference, and simulator behavior belong to their owners. A contract change should be checked against animator, training, and deployment consumers.

See [motion format](../../docs/contracts/motion-v1.md), [marking contract](../../docs/contracts/marking-v1.md), and [architecture](../../docs/architecture.md). This directory is an ownership boundary, not a proposal for a Python package named `types`.
