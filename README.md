# Adaptive Multi-Objective LLVM Reinforcement Learning

AMO-LLVM is a reproducible compiler-systems research prototype for adaptive
LLVM pass selection. A C++ LLVM 18 New Pass Manager plugin extracts 23 dynamic
IR features after each action. A Gymnasium-compatible Python environment applies
one real optimization pass, verifies it, links an executable, differentially
checks deterministic output, and records runtime, code size, compilation time,
search cost, and the best valid candidate.

The repository implements PPO, replay DQN, explicit Double DQN, a pure-Python
random forest, and a linear contextual bandit alongside LLVM `-O0/-O2/-O3/
-Oz` and search baselines. All methods use the same action, reward, reference,
and accounting definitions. The revised manifest targets 20 deterministic
local programs split into 10 training, 4 validation, and 6 test workloads, plus
configured PolyBench/C 4.2.1 and MiBench workloads.

The committed `reports/` and historical study artifacts describe the original
small-corpus pilot. They are not results from the revised protocol. The
revised infrastructure is being prepared in the `revised-experiments` branch;
do not interpret historical CSV values as outcomes of the 22-program study.

## Historical pilot result

All 170 main summary records and all 24 ablation records passed LLVM
verification and differential correctness. The committed-revision run also
preserves 1,895 pass attempts, including five rejected failures, plus every one
of 200 fixed-search trials. On the five-program evaluation set, PPO, DQN, and
Double DQN had geometric-mean `-O0` speedups of **1.119**, **1.155**, and
**1.233**, versus **1.433** for `-O2`. Exact paired tests were not significant
after Holm correction. Fixed-budget random search reached **1.355**, but used
about **47.8 candidate evaluations per program** versus about **5.2–6.0** for
the learned methods. These results are small-corpus negative/inconclusive
findings, not evidence of general RL superiority.

See [`docs/experimental_results.md`](docs/experimental_results.md) and the
generated [`reports`](reports).

## Requirements

- Linux x86-64; the reference run used Ubuntu 24.04.5
- Git, a C/C++ build toolchain, Conda or Miniforge
- at least 10 GB free for external suites and experiment artifacts

`environment.yml` pins Python 3.12.3, LLVM/Clang 18.1.3, CMake 3.28.3, Ninja
1.11.1, and PyYAML. CMake rejects a different LLVM major version.

## Quick start: reproducible Conda build

```bash
git clone https://github.com/nj2216/adaptive-llvm-rl.git
cd adaptive-llvm-rl
git switch revised-experiments

conda env create --file environment.yml
conda activate adaptive-llvm-rl

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=/usr/bin/cc \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DLLVM_DIR="$CONDA_PREFIX/lib/cmake/llvm"
cmake --build build --parallel 2

clang --version
opt --version
python -m unittest discover -v
```

The agents use small explicit pure-Python networks. No GPU or deep-learning
wheel is required.

Helper scripts for every remaining phase:

```bash
scripts/setup_environment.sh
scripts/run_smoke.sh
scripts/run_full_experiment.sh
scripts/generate_reports.sh
scripts/package_artifacts.sh
```

`setup_environment.sh` creates/reuses the Conda environment, builds the LLVM
plugin, fetches pinned suites, and runs the full test suite. `run_smoke.sh`
checks the complete pipeline with one seed, two episodes, and two random
trials. `run_full_experiment.sh` executes characterization, training,
validation selection, held-out evaluation, ablations, statistics, and figures.
`generate_reports.sh` regenerates reports from existing JSONL artifacts, and
`package_artifacts.sh` creates a checksummed result archive.

## Benchmark inputs

```bash
benchmarks/fetch_suites.sh
```

This checks out pinned PolyBench/C and MiBench commits; cBench acquisition is
documented as unavailable and is covered under limitations. Upstream source is
not vendored into the repository. The manifest enforces 10 training, 4
validation, 6 local test, and 2 external programs with unique source sets and
workload metadata.

## Characterize the local benchmark corpus

```bash
python3 -m environment.benchmark_characterization \
  --timed-runs 12 --runs-per-sample 16 \
  --affinity-cpu 0 \
  --stability-cv-threshold 0.05 --workload-scale 1 \
  --output reports/revised/benchmark_characterization.csv
```

This compiles each selected workload at `-O0`, runs one warmup and 12 timed
samples (16 CPU-pinned executions per sample by default), and writes median runtime,
coefficient of variation,
stability, checksum, and workload metadata to
`reports/benchmark_characterization.csv`.

## Reproduce the revised study

The main runner records its Git revision and therefore requires a clean
worktree. Commit configuration/infrastructure changes before the
manifest-producing run, or reproduce from a fresh clone:

```bash
git status --short
python -m experiments.run_experiments
```

This trains five methods with the configured independent seeds, saves short,
medium, and long RL checkpoints, selects frozen checkpoints on validation data
only, then evaluates test and external programs at 0.1, 0.25, 0.5, and 1.0
seconds of actual aggregate candidate compiler time.

For an orchestration smoke test, reduce only the seed, episode, and trial
counts:

```bash
python -m experiments.run_experiments \
  --seeds 7 --episodes 2 --random-trials 2
```

A smoke run validates wiring; it is not a publishable result.

## Generate ablations, reports, and figures

```bash
python -m experiments.run_ablations
python -m evaluation.statistical_analysis
python -m evaluation.generate_figures
```

| Output | Meaning |
| --- | --- |
| `reports/revised/benchmark_characterization.csv` | O0 runtime stability and checksums |
| `reports/revised/per_program.csv` | per-program speedup, variability, savings, failures |
| `reports/revised/summary.csv` | method/budget geometric means and bootstrap intervals |
| `reports/revised/family.csv` | workload-family aggregation |
| `reports/revised/statistical_tests.csv` | paired tests, Holm correction, effect sizes |
| `reports/revised/ablations.csv` | validation-only ablation outcomes |
| `reports/revised/pareto.csv` | runtime/code-size frontier |
| `reports/revised/training_curves.csv` | training reward histories |
| `reports/revised/figures/*.svg` | budget, convergence, generalization, ablation, per-program, overhead, and Pareto figures |

All figures are generated from JSONL/CSV records; there are no manually entered
experimental values. Raw summaries, search trials, and every candidate attempt
are in `experiments/revised/results/`.
`experiments/revised/results/manifest.json` records
configuration, source, benchmark, plugin, toolchain, platform, and Git hashes.
Training histories, transitions, and checkpoints are in
`experiments/revised/logs/`, `experiments/revised/transitions/`, and
`experiments/revised/checkpoints/`.

Revised-run outputs are isolated below `experiments/revised/` and
`reports/revised/`; the committed pilot artifacts are never overwritten.

## Troubleshooting

- `LLVM tool ... not found`: activate `adaptive-llvm-rl` and verify
  `$CONDA_PREFIX/bin/clang` and `$CONDA_PREFIX/bin/opt`.
- `AmoFeatures.so` missing: rerun the CMake build with the active environment's
  `LLVM_DIR`.
- external benchmark missing: rerun `benchmarks/fetch_suites.sh`.
- dirty-tree manifest error: commit the source/configuration or use a clean
  clone.
- a search record slightly exceeds its ceiling: compare
  `search_budget_seconds`, `search_compiler_seconds`, and
  `search_budget_utilization`; an in-flight candidate can finish after the
  final permitted start.

## Repository map

```text
llvm/          C++ dynamic feature plugin
environment/   LLVM execution, correctness, measurement, MDP, reward
agents/        PPO, DQN, Double DQN, training entry points
benchmarks/    local programs and pinned upstream suite metadata
configs/       compiler, environment, agent, benchmark, experiment config
experiments/   normalization, study, ablation orchestration, saved data
evaluation/    baselines, evaluation, statistics, generated SVGs
tests/         unit and integration tests
docs/          architecture, methodology, results, limitations, outline
```

## Documentation

- [`docs/research_plan.md`](docs/research_plan.md)
- [`docs/environment_setup.md`](docs/environment_setup.md)
- [`docs/system_architecture.md`](docs/system_architecture.md)
- [`docs/implementation_details.md`](docs/implementation_details.md)
- [`docs/experiment_log.md`](docs/experiment_log.md)
- [`docs/experimental_results.md`](docs/experimental_results.md)
- [`docs/limitations.md`](docs/limitations.md)
- [`docs/research_paper_outline.md`](docs/research_paper_outline.md)
- [`docs/research_paper.md`](docs/research_paper.md)
