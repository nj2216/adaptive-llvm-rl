#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

run_stage "Environment validation" require_conda_environment
run_stage "Clean-worktree validation" require_clean_tree

run_stage "Benchmark characterization" python -m environment.benchmark_characterization \
  --timed-runs 12 \
  --runs-per-sample 16 \
  --affinity-cpu "${AFFINITY_CPU:-0}" \
  --stability-cv-threshold 0.05 \
  --workload-scale "${WORKLOAD_SCALE:-1}" \
  --output reports/revised/benchmark_characterization.csv

run_stage "Main revised experiment" python -m experiments.run_experiments
run_stage "Ablation experiment" python -m experiments.run_ablations
run_stage "Statistical report generation" python -m evaluation.statistical_analysis
run_stage "Figure generation" python -m evaluation.generate_figures

log_ok "Experiment and report generation completed."
echo "Results: experiments/revised and reports/revised"
