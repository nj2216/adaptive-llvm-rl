#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

printf 'AMO-LLVM experiment status at %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf '%s\n' '========================================'

printf '\nGit repository\n'
git --no-pager status --short --branch
git --no-pager log -1 --format='commit: %h %s'

printf '\nExperiment processes\n'
processes=$(ps -eo pid,etime,%cpu,%mem,stat,args --sort=-%cpu \
  | grep -E 'experiments\.run_experiments|evaluation\.statistical_analysis|evaluation\.generate_figures|run_training_scalability|run_full_experiment|run_smoke' \
  | grep -v grep || true)
if [[ -n "$processes" ]]; then
  printf '%s\n' "$processes"
else
  echo 'No AMO-LLVM experiment process is currently running.'
fi

printf '\nArtifact completeness\n'
required=(
  experiments/revised/results/manifest.json
  experiments/revised/results/training.json
  experiments/revised/results/baselines.jsonl
  experiments/revised/results/agents.jsonl
  experiments/revised/results/random_search_trials.jsonl
  reports/revised/summary.csv
)
for path in "${required[@]}"; do
  if [[ -f "$path" ]]; then
    printf 'FOUND  %-70s %s\n' "$path" "$(stat -c '%y %s bytes' "$path")"
  else
    printf 'MISSING %-70s\n' "$path"
  fi
done

printf '\nNewest training logs\n'
find experiments/revised/logs -maxdepth 1 -type f -name '*.jsonl' -printf '%T@ %p\n' \
  | sort -nr \
  | head -10 \
  | awk '{$1=""; sub(/^ /, ""); print}'

printf '\nNewest checkpoints\n'
find experiments/revised/checkpoints -maxdepth 2 -type f -name '*.json' -printf '%T@ %p\n' \
  | sort -nr \
  | head -10 \
  | awk '{$1=""; sub(/^ /, ""); print}'
