#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_conda_environment
require_clean_tree

python -m experiments.run_experiments \
  --seeds "7,17,29,41,53,67,79,97,109,127" \
  --episodes 100 \
  --random-trials 8

python -m evaluation.statistical_analysis
python -m evaluation.generate_figures

echo "Training scalability experiment completed."
echo "Results: experiments/revised/results"
echo "Reports: reports/revised"
