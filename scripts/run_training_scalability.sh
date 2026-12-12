#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_stage "Environment validation" require_conda_environment
run_stage "Clean-worktree validation" require_clean_tree

log_info "Study: 3 RL algorithms x 10 seeds x 100 episodes"
log_info "Checkpoints: 10, 25, 50, 75, 100 episodes"
log_info "Evaluation budgets: 0.1, 0.25, 0.5, 1.0 seconds"
log_info "Random-search trials: 8"

run_stage "Training and primary evaluation" python -m experiments.run_experiments \
  --seeds "7,17,29,41,53,67,79,97,109,127" \
  --episodes 100 \
  --random-trials 8

run_stage "Statistical report generation" python -m evaluation.statistical_analysis
run_stage "Figure generation" python -m evaluation.generate_figures

log_ok "Training scalability experiment completed."
echo "Results: experiments/revised/results"
echo "Reports: reports/revised"
