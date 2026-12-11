# Adaptive Multi-Objective LLVM Reinforcement Learning

AMO-LLVM is a reproducible compiler-systems research prototype for adaptive
LLVM pass selection. A C++ LLVM 18 New Pass Manager plugin extracts 23 dynamic
IR features after each action. A Gymnasium-compatible Python environment applies
one real optimization pass, verifies it, links an executable, differentially
checks deterministic output, and records runtime, code size, compilation time,
search cost, and the best valid candidate.

The repository implements PPO, replay DQN, explicit Double DQN, LLVM `-O0/-O2/
-O3/-Oz`, fixed heuristic, random, greedy, and best-discovered-sequence search.
The active protocol contains 22 independent program identities: 10 training,
4 validation, 6 test, and 2 external-suite workloads. It uses 10 seeds, 2
warmups, 12 timed samples, CPU pinning when supported, and shared per-program
`-O0` reference samples for every method.

## Current result

The committed report below is the historical five-program pilot and is not a
claim for the revised design. In that pilot, `llvm-O0` was 0.833x because its
row used a separately timed `-O0` executable. The evaluation now defines
\(S_{p,m}=T_{p,O0}/T_{p,m}\) from one shared median reference and guarantees
that `llvm-O0` is exactly 1.0x.

All 170 historical main summary records and all 24 historical ablation records passed LLVM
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

## Toolchain

The implementation is pinned to:

- Ubuntu 24.04.5
- LLVM, Clang, opt: 18.1.3
- CMake 3.28.3, Ninja 1.11.1
- Python 3.12.3
- PyYAML 6.0.1

Ubuntu's package repositories provided LLVM 18.1.3 rather than the plan's
initial 18.1.8 target. The compiler version is enforced by CMake.

## Build and verify

```bash
conda activate adaptive-llvm-rl
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=/usr/bin/cc \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DLLVM_DIR="$CONDA_PREFIX/lib/cmake/llvm"
cmake --build build --parallel 2
python -m unittest discover -v
```

The RL implementation deliberately uses explicit, small pure-Python networks
and a standard-library/stateless dependency graph. This avoids a GPU or large
deep-learning wheel and makes the Double DQN target directly inspectable.

## Fetch optional upstream benchmark sources

```bash
benchmarks/fetch_suites.sh
```

This checks out pinned PolyBench/C and MiBench commits; cBench acquisition is
documented as unavailable and is covered under limitations. Upstream source is
not vendored into the repository.

## Reproduce the study

```bash
python3 -m experiments.validate_benchmarks
python3 -m experiments.validate_protocol
python3 -m experiments.prepare_normalization
python3 -m experiments.run_ablations
python3 -m experiments.select_reward
python3 -m experiments.select_models
python3 -m experiments.run_simple_baselines
python3 -m evaluation.evaluate_baselines
python3 -m evaluation.evaluate_agents --checkpoint-directory experiments/checkpoints/selected
python3 -m experiments.run_family_holdouts
python3 -m evaluation.statistical_analysis
python3 -m evaluation.generate_figures

`python3 -m experiments.run_experiments` runs this sequence after rejecting a
dirty worktree and records start/end machine conditions in the manifest.
```

Main raw summaries, all random-search trials, every baseline/agent candidate
attempt, shared `-O0` references, per-seed summaries, and family-holdout rows
are under `experiments/results/`. Configuration, source,
benchmark, plugin, and tool hashes plus the committed implementation revision
are in `experiments/results/manifest.json`. Training transitions/logs are under
`experiments/transitions/` and `experiments/logs/`, and checkpoints are under
`experiments/checkpoints/`.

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
