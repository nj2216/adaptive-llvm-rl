# Experiment Log

This log records actual work and commands. It does not claim unexecuted
experiments.

## 2026-12-10 — Stage 1: environment

- Inspected Ubuntu 24.04.5, AMD EPYC 9V74, 2 vCPUs, 7.5 GiB RAM, 9.7 GiB free.
- Installed exact Ubuntu packages for LLVM/Clang 18.1.3, LLVM dev files, CMake
  3.28.3, and Ninja 1.11.1.
- Verified source compile, bitcode emission, `instcombine`, textual IR,
  verifier, and linked optimized executable.
- The original and optimized sample both exited correctly with expected
  output.
- File: `docs/environment_setup.md`.

## Stage 2: LLVM infrastructure

Command:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DLLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm
cmake --build build --parallel 2
```

Implemented `amo-features`, 23 JSON metrics, and schema validation. A loop
fixture changed from 30 to 26 instructions after `instcombine`. Implemented
one-pass `opt` execution with timeout, verifier, change hash, metadata, and
explicit failure behavior. The configured seven passes all passed integration
tests.

## Stage 3: benchmarks and correctness

Added six identity-separated local C workloads, PolyBench/Jacobi and
MiBench/qsort manifest support, source/bitcode/executable path handling,
reference differential behavior, warmup/repeats, median runtime, binary bytes,
compile timing, and LLVM verification.

Pinned upstream PolyBench and MiBench commits with
`benchmarks/fetch_suites.sh`. cBench source acquisition could not be pinned and
is recorded as unavailable; a general multi-source manifest permits later
integration. No cBench result is claimed.

All eight catalog programs compiled and produced reference-matching output.

## Stage 4: Gymnasium-compatible environment

Implemented 64-value dynamic observations, train-only normalization, rewards,
STOP, action and compilation budgets, rollback, failed candidate rejection,
best-candidate tracking, and JSONL transitions. Native Gymnasium is used when
available; an API-compatible fallback is supplied.

Random and deterministic action smoke tests exercised reset/step and static
feature mode.

## Stage 5: agents

Implemented explicit pure-Python MLP backpropagation/Adam, PPO, replay DQN, and
Double DQN. A unit test verifies differing DQN and Double DQN targets.

Smoke-training command sequence:

```bash
python3 -m experiments.prepare_normalization
python3 -m agents.train_ppo --seed 1 --episodes 2
python3 -m agents.train_dqn --seed 1 --episodes 2
python3 -m agents.train_double_dqn --seed 1 --episodes 2
```

All three saved and reloaded valid checkpoints.
The seed-1 smoke checkpoints/logs are retained as development artifacts but
are excluded by `manifest.json`; every main result and training curve selects
only the configured five seeds 7, 17, 29, 41, and 53.

## Stages 6–7: baselines and full study

Command:

```bash
python3 -m experiments.run_experiments
```

Configured seeds: 7, 17, 29, 41, 53. Each algorithm trained for 12 episodes.
The final implementation-rerun finished in **618.59 s**, producing:

- 95 baseline/search evaluation rows,
- 75 agent evaluation rows,
- 200 retained random-search trial rows,
- 1,895 baseline/agent pass-attempt records (1,890 successful measurements
  and five safely rejected failures),
- 15 main checkpoints,
- 180 selected-seed training rows,
- zero incorrect final candidates.

The manifest records source/configuration/benchmark/plugin hashes, version
18.1.3, platform, the clean Git revision
`573621380bce9a974861065f87483912ecacb57e`, and per-seed training costs. Raw
files are
`experiments/results/baselines.jsonl` and
`experiments/results/agents.jsonl`; every search trial and candidate transition
is stored separately under the same directory.

## Stage 8: ablations

Command:

```bash
python3 -m experiments.run_ablations
```

Completed one six-episode PPO exploration for each of: dynamic/full, static
features, no history, runtime-only reward, size-only reward, no compilation
penalty, short action budget, and reduced action set. This yielded 24/24 correct
validation/test candidates. Cross-benchmark results use the main study's
separate PolyBench/MiBench split.

## Stage 9: analysis

Commands:

```bash
python3 -m evaluation.statistical_analysis
python3 -m evaluation.generate_figures
```

Generated 6 CSV tables and 6 SVG figures. Statistics use deterministic
bootstrap intervals, paired exact Wilcoxon signed-rank tests, Holm correction,
and data-derived Pareto dominance. Figures include performance, binary size,
compile time, training curves, Pareto front, and ablations.

## Test summary

```bash
python3 -m unittest discover -v
```

The suite covers:

- plugin/schema/dynamic features,
- all configured pass pipelines,
- invalid action and path handling,
- eight benchmark programs and differential correctness,
- Gymnasium reset/step/STOP/truncation/static-feature behavior,
- normalizer persistence/reward validation,
- MLP/PPO/replay,
- explicit Double DQN target equation.

No known integration test failure remains. The external wheel installation
request and cBench retrieval are limitations, not test failures.
