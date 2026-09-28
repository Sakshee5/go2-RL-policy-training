# Go2 description

`go2-description` exposes the `go2_description` Python package. It owns one packaged copy of the raw Go2 XML/meshes and the common joint/foot identity and motor mapping. Training and animator consume the same raw assets; each simulator retains its own configuration overlays.

See [asset provenance](../../../docs/migration/go2-asset-provenance.md). The deployed Unitree simulator's model remains an explicit dependency variant pending [physics baseline reconciliation](../../../docs/cleanup-backlog.md). Shared geometry alone does not guarantee equivalent dynamics.

Applications install this package through local uv path dependencies. Checkout reference-data discovery uses the repository marker or `GO2_REPO_ROOT`; geometry remains packaged with the distribution.
