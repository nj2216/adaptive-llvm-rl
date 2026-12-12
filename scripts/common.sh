#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Required command not found: $1" >&2
    exit 1
  fi
}

require_conda_environment() {
  if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "Activate the Conda environment first: conda activate adaptive-llvm-rl" >&2
    exit 1
  fi
  if [[ ! -x "$CONDA_PREFIX/bin/clang" || ! -x "$CONDA_PREFIX/bin/opt" ]]; then
    echo "The active Conda environment is missing LLVM 18 clang or opt." >&2
    exit 1
  fi
  if [[ ! -f build/llvm/AmoFeatures.so ]]; then
    echo "The LLVM feature plugin is missing. Run scripts/setup_environment.sh first." >&2
    exit 1
  fi
}

require_clean_tree() {
  if [[ -n "$(git status --porcelain)" ]]; then
    echo "A clean Git worktree is required for reproducible manifests." >&2
    git --no-pager status --short >&2
    exit 1
  fi
}
