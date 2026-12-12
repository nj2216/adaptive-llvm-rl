#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_conda_environment
require_clean_tree

python -m environment.benchmark_characterization \
  --timed-runs 12 \
  --runs-per-sample 16 \
  --affinity-cpu "${AFFINITY_CPU:-0}" \
  --stability-cv-threshold 0.05 \
  --workload-scale "${WORKLOAD_SCALE:-1}" \
  --output reports/revised/benchmark_characterization.csv

python -m experiments.run_experiments
python -m experiments.run_ablations
python -m evaluation.statistical_analysis
python -m evaluation.generate_figures

echo "Experiment and report generation completed."
echo "Results: experiments/revised and reports/revised"
