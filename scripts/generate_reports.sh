#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_command python
require_conda_environment

for required in \
  experiments/revised/results/baselines.jsonl \
  experiments/revised/results/agents.jsonl \
  experiments/revised/results/ablations.jsonl \
  experiments/revised/results/manifest.json; do
  if [[ ! -f "$required" ]]; then
    echo "Missing required experiment artifact: $required" >&2
    exit 1
  fi
done

python -m evaluation.statistical_analysis
python -m evaluation.generate_figures

echo "Reports generated under reports/revised"
