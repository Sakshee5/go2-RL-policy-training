# Go2 description

`go2-description` exposes `go2_description`: packaged raw Go2 XML/meshes, joint/foot identity, and motor mapping. Training and animator share these assets; simulator-specific overlays remain with their consumers. The Unitree deployment simulator retains its model variant pending [physics reconciliation](../../../docs/cleanup-backlog.md).

Assets originate from [Unitree RL MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab), commit `a3cc612e9a3b13f365608121331e331d9f9dcc48`, path `src/assets/robots/unitree_go2/`, originally copied on 2026-03-24. Preserve upstream notices and consult the upstream asset licensing terms when redistributing; matching asset bytes do not establish additional redistribution rights.

Applications install this package through local uv path dependencies. Geometry is packaged with the distribution; checkout reference-data discovery uses `.go2-monorepo` or `GO2_REPO_ROOT`.
