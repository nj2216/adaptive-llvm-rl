#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_command python
require_conda_environment
run_stage "Clean-worktree validation" require_clean_tree

log_info "Starting smoke run: 1 seed, 2 episodes, 2 random trials"
run_stage "Smoke experiment" python -m experiments.run_experiments \
  --seeds 7 \
  --episodes 2 \
  --random-trials 2

echo "Smoke run completed: experiments/revised"
