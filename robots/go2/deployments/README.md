# Go2 deployment definitions

Reserved for reproducible Go2 deployment builds and containers. No container or new deployment mechanism is introduced in the first migration.

Current inference, teleoperation, and local DDS simulation live in [runtime](../runtime/README.md); configuration lives in `../configs`, and selected policy bundles live in `../../../policies/go2`.

Before implementing a container, agree on target hardware/OS, native CycloneDDS compatibility, device/network access, and model delivery. Keep robot-specific build definitions here and reusable runtime code in its owning package.
