#!/usr/bin/env bash
# Build the native library matching the existing Go2 DDS baseline.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/third_party/cyclonedds"
REV=9995905bce6c4cf9f740d6438bbf7fcfd1c83dfd
for tool in git cmake cc; do command -v "$tool" >/dev/null; done
if [[ ! -d "$SRC/.git" ]]; then
  git clone https://github.com/eclipse-cyclonedds/cyclonedds.git "$SRC"
  git -C "$SRC" checkout --detach "$REV"
fi
if [[ "$(git -C "$SRC" rev-parse HEAD)" != "$REV" ]]; then
  echo "Expected CycloneDDS $REV; existing source differs at $SRC. Resolve explicitly before building." >&2
  exit 1
fi
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$SRC/install" -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build "$SRC/build" --parallel
cmake --install "$SRC/build"
