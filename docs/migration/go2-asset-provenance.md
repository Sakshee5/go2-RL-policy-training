# Go2 asset provenance

This repo vendors the Go2 simulation asset locally so the training examples can run without installing `unitree_rl_mjlab` as a Python package.

## Source
- upstream repo: https://github.com/unitreerobotics/unitree_rl_mjlab
- upstream commit: `a3cc612e9a3b13f365608121331e331d9f9dcc48`
- upstream path: `src/assets/robots/unitree_go2/`
- vendored on: `2026-03-24`

## Local location
- Python entrypoint: `src/go2_rl_skills_v1/assets/robots/unitree_go2/go2_constants.py`
- MJCF: `src/go2_rl_skills_v1/assets/robots/unitree_go2/xmls/go2.xml`
- meshes: `src/go2_rl_skills_v1/assets/robots/unitree_go2/xmls/assets/`

## Intent
We still treat MJLab as the main framework dependency.

We do **not** want the project runtime path to depend on `unitree_rl_mjlab` task/config packages or its top-level `src` Python package. The vendored asset keeps the useful robot model while letting the examples, configs, runners, and docs stay project-owned.
