#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_command conda
if ! conda env list | awk '{print $1}' | grep -Fxq adaptive-llvm-rl; then
  conda env create --file environment.yml
fi

conda run -n adaptive-llvm-rl cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=/usr/bin/cc \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DLLVM_DIR="$(
    conda run -n adaptive-llvm-rl printenv CONDA_PREFIX | tr -d '\r'
  )/lib/cmake/llvm"
conda run -n adaptive-llvm-rl cmake --build build --parallel 2
benchmarks/fetch_suites.sh
conda run -n adaptive-llvm-rl python -m unittest discover -v
