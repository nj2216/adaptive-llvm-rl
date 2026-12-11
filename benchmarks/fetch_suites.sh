#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
vendor="$root/benchmarks/vendor"
mkdir -p "$vendor"

fetch() {
  local name="$1"
  local repository="$2"
  local commit="$3"
  if [[ ! -d "$vendor/$name/.git" ]]; then
    git clone --depth 1 "$repository" "$vendor/$name"
  fi
  git -C "$vendor/$name" fetch --quiet --depth 1 origin "$commit"
  git -C "$vendor/$name" checkout --quiet "$commit"
}

fetch \
  polybench \
  https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1.git \
  3e872547cef7e5c9909422ef1e6af03cf4e56072

fetch \
  mibench \
  https://github.com/embecosm/mibench.git \
  0f3cbcf6b3d589a2b0753cfb9289ddf40b6b9ed8
