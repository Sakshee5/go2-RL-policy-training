#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/outputs/uv-cache}"
component="${1:-all}"
# Each component has an explicit environment; do not inherit another project's override.
unset UV_PROJECT_ENVIRONMENT
case "$component" in train|deploy|animate|artifacts|all) ;; *) echo 'Usage: scripts/bootstrap.sh {train|deploy|animate|artifacts|all}' >&2; exit 2;; esac
if [[ "$component" == train || "$component" == all ]]; then
  git submodule update --init --recursive third_party/mjlab
  extra="${GO2_TRAIN_EXTRA:-cu128}"
  [[ "$extra" == cpu || "$extra" == cu128 ]] || { echo 'GO2_TRAIN_EXTRA must be cpu or cu128' >&2; exit 2; }
  if [[ "$extra" == cu128 ]]; then export UV_PROJECT_ENVIRONMENT="$ROOT/simulation/go2/mjlab/.venv-cu128"; fi
  uv sync --locked --project simulation/go2/mjlab --extra "$extra" --python 3.12
  unset UV_PROJECT_ENVIRONMENT
fi
if [[ "$component" == deploy || "$component" == all ]]; then
  # Pygame is built against system SDL so Joy-Con discovery uses Linux udev.
  if [[ "$(uname -s)" == Linux ]]; then
    missing_sdl_build_deps=false
    for tool in cc make pkg-config sdl2-config; do
      if ! command -v "$tool" >/dev/null; then
        missing_sdl_build_deps=true
      fi
    done
    if ! command -v pkg-config >/dev/null || ! pkg-config --exists sdl2 SDL2_image SDL2_mixer SDL2_ttf freetype2; then
      missing_sdl_build_deps=true
    fi
    if [[ "$missing_sdl_build_deps" == true ]]; then
      echo 'Deployment requires system SDL development libraries to build pygame.' >&2
      echo 'On Ubuntu/Debian, install them with:' >&2
      echo 'sudo apt install build-essential pkg-config libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev libsdl2-ttf-dev libfreetype6-dev libportmidi-dev' >&2
      exit 1
    fi
  fi
  git submodule update --init --recursive third_party/unitree_sdk2_python third_party/unitree_mujoco
  "$ROOT/scripts/setup_cyclonedds.sh"
  export CYCLONEDDS_HOME="$ROOT/third_party/cyclonedds/install"
  uv sync --locked --project robots/go2/runtime --python 3.12
fi
if [[ "$component" == animate || "$component" == all ]]; then
  uv sync --locked --project tools/robot_animator --python 3.12
fi
if [[ "$component" == artifacts || "$component" == all ]]; then
  uv sync --locked --project tools/policy_artifacts --python 3.12
fi
