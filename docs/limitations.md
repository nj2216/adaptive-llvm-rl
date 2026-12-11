# Limitations and Threats to Validity

## Scale and statistical power

- The saved pilot used only three local training programs, five evaluation
  programs, and five seeds. Those artifacts remain historical and cannot
  support broad population claims.
- The revised design contains 22 identities (10 train, 4 validation, 6 test,
  and 2 external), 10 main seeds, and 12 timed runs. New confidence intervals
  bootstrap program-level geometric means rather than repeated timing runs.
- The reward sweep uses validation programs and the original five seeds. It
  remains limited in training length and should be repeated after the selected
  configuration is evaluated once on the held-out test set.
- Exact p-values are computed for five paired programs. Wide/nonparametric
  uncertainty is retained and no trend is labeled significant.

## Hardware and measurement

- The pilot host exposed two vCPUs in a KVM virtual machine without affinity
  or machine-condition provenance. The revised runner pins timed children when
  the OS exposes allowed CPUs and records CPU model, frequency behavior,
  temperature, load, affinity, and `perf` availability. Tenant isolation and
  unprivileged hardware counters may still be unavailable.
- Several deterministic programs execute for roughly 1–3 ms, so process
  startup/scheduler noise is a material fraction of runtime.
- The saved pilot used the median of three samples after one warmup. The
  revised protocol uses two warmups and 12 timed samples, and reports sample
  median, median absolute deviation, min, max, failure rate, and invalid-candidate
  count. Programs with sub-millisecond runtimes still require longer inputs or
  batching for stable material differences.
- Offline training cost, candidate execution, pass cost, policy inference, and
  compilation are separately logged; their wall clocks nevertheless depend on
  the same constrained machine.

## Compiler and action coverage

- LLVM is 18.1.3, not the proposal's aspirational 18.1.8, because 18.1.3 was
  the compatible Ubuntu package. Pass names/order semantics can vary by
  release.
- The action set covers seven common transformations, not the complete LLVM
  optimization pipeline.
- Module-level New Pass Manager adaptors are used with verified invocations.
  They are fixed for LLVM 18.1.3.
- Executable files clustered around 16 KiB; ELF section/alignment granularity
  overwhelmed most code-size changes. Code size is measured in bytes, not IR
  text/object code size.

## Correctness

LLVM verifier success establishes IR well-formedness only. Differential
testing uses one deterministic source invocation per program and compares
stdout and exit status. It does not prove semantic equivalence, cover
undefined behavior, inputs, side effects, filesystem interaction, or target
variants. No sanitizer campaign or formal equivalence checker was feasible in
this pilot.

## Benchmarks and licensing

PolyBench/C and MiBench were fetched at pinned commits and remain ignored
upstream working copies. Only one program from each suite is currently
executed. cBench could not be acquired from a stable pinned repository in the
available environment, so no cBench claim is made. The manifest loader and
multi-source compiler support are suitable for future integration.

The local program suite is intentionally small and not representative of large
server, system, C++, or production compiler workloads.

## Environment and machine learning

- The available runtime did not authorize external wheel installation. The
  fallback implementation uses pure-Python one-hidden-layer networks rather
  than a production ML framework and lacks native GPU support.
- If Gymnasium is not installed, the environment uses a contract-compatible
  lightweight `Env`/`Box`/`Discrete` implementation. Third-party Gymnasium
  checker compliance was therefore not executable in the host.
- Twelve episodes per seed are insufficient for a converged-capacity claim.
  DQN replay starts learning once 12 transitions are available.
- The constrained network and manual optimizer have been tested for shape,
  target, checkpoint, and rollout behavior but not compared against a mature
  framework's optimizer.
- Static/history and reward/budget ablations each use their exact
  representation's train-only normalizer, avoiding a base-normalizer
  confound. They remain single-seed and undertrained.
- Reward weights and action-budget ablations are single-seed; selection among
  them was not used to alter the main test protocol.

## Validity of conclusions

The main answer is negative/inconclusive: the learned policies were correct and
improved over `-O0`, but did not exceed `-O2` and showed no significant paired
advantage. The results do not justify novelty, general superiority, or broad
deployment claims. The study's value is the reproducible compiler-first
framework and the explicit search-cost/correctness accounting.
