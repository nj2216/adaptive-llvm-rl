#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_command tar

timestamp="${1:-$(date -u +%Y%m%dT%H%M%SZ)}"
destination="reproducibility-${timestamp}.tar.gz"

for required in \
  experiments/revised/results/manifest.json \
  reports/revised/summary.csv; do
  if [[ ! -f "$required" ]]; then
    echo "Missing completed artifact: $required" >&2
    exit 1
  fi
done

tar -czf "$destination" \
  experiments/revised/results \
  experiments/revised/logs \
  experiments/revised/transitions \
  experiments/revised/checkpoints \
  reports/revised \
  configs \
  docs/experiment_log.md

sha256sum "$destination" | tee "$destination.sha256"
