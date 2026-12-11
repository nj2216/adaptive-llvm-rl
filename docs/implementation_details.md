# Implementation Details

## LLVM feature schema

The version-1 feature object contains 23 numerical values:

1. instruction count
2. basic-block count
3. defined-function count
4. loop count
5. average loop depth
6. maximum loop depth
7. CFG edge count
8. branch count
9. conditional-branch count
10. unconditional-branch count
11. load count
12. store count
13. alloca count
14. arithmetic-instruction count
15. comparison count
16. PHI count
17. call count
18. vector-instruction count
19. integer-result instruction count
20. floating-point-result instruction count
21. average block size
22. memory ratio
23. branch ratio

Only defined functions are counted. `CallBase` includes call-like operations.
Loop depth comes from LLVM `LoopInfo`; ratios use zero-safe denominators.
Declarations are excluded. Module identity and source filename are metadata,
not model inputs.

## Observation

The environment's 71-value observation is:

- current 23 IR features (or frozen initial features in the static ablation),
- 23 differences from the preceding accepted state,
- 7 pass counts,
- 8-value one-hot previous action (including STOP),
- action-step fraction,
- compilation-budget fraction,
- remaining-budget fraction,
- normalized candidate-evaluation count,
- failed-candidate fraction,
- last pass change and success,
- last pass cost as a budget fraction,
- last candidate correctness,
- normalized LLVM optimization-remark count.

The normalizer is fitted from training programs only. For this study it uses
one initial state plus the independently reset result of each of the seven
passes for each of the ten identity-separated training programs. Its mean and
standard deviation are stored in `experiments/normalizers/train-split.json`;
values outside 20 standard deviations are clipped. Every ablation representation
has a separately fitted train-only normalizer.

## Actions and pass scopes

The action IDs, in fixed order, are:

1. `instcombine`
2. `simplifycfg`
3. `gvn`
4. `licm`
5. `loop-unroll`
6. `loop-vectorize`
7. `sroa`
8. `stop`

Every non-STOP pipeline was executed with LLVM 18.1.3 and `-verify-each` in the
integration test. A no-op is a valid action and retains its measured cost.
There is no action mask because all seven tested pass pipelines are accepted
at module-pipeline entry on the pinned build. The reduced-action ablation uses
`instcombine`, `simplifycfg`, `gvn`, and STOP.

## Reward

For consecutive valid candidates, reward is:

```text
w_T (T_(t-1) - T_t) / T_O0
+ w_Z (Z_(t-1) - Z_t) / Z_O0
- w_C ΔC / C_max
```

Default weights are `(0.5, 0.3, 0.2)` before the validation reward sweep. `ΔC`
is the measured pass plus candidate compile/link wall time, excluding benchmark
execution and offline RL training. Search cost and final program compilation
remain separate fields in every result.
Incorrect candidates receive `-3`; pass failures receive `-2`. A compiler or
candidate timeout has the same explicit failure path. A failed transition does
not replace current bitcode or features.

The best-deployable candidate is the accepted state maximizing:

```text
- w_T log(T / T_O0)
- w_Z log(Z / Z_O0)
- w_C cumulative_compilation / C_max
```

STOP has zero immediate reward; it terminates and preserves the best candidate.

## Algorithms

All agents use a 64-to-24-to-action fully connected network. PPO has separate
actor and critic networks. DQN and Double DQN have online and target networks,
target copies, a replay buffer, epsilon-greedy exploration, and Adam updates.

Standard DQN target:

```text
y = r + gamma * (1 - done) * max_a Q_target(s', a)
```

Double DQN target, implemented explicitly:

```text
a* = argmax_a Q_online(s', a)
y  = r + gamma * (1 - done) * Q_target(s', a*)
```

A unit test sets online and target Q values so these formulas produce distinct
targets (5.5 versus 1.9).

PPO collects per-episode rollouts, computes GAE with `gamma=0.95` and
`lambda=0.9`, normalizes advantages, minimizes clipped actor loss
(`epsilon=0.2`), and also updates the critic with value MSE. Entropy
coefficient is 0.01. Each main run trains for 12 episodes; this is deliberately
a constrained proof/evaluation, not a converged large-scale RL study.

## Baselines

- direct LLVM `-O0`, `-O2`, `-O3`, and `-Oz`,
- one random discrete-action episode,
- a fixed heuristic order: SROA, instcombine, simplifycfg, GVN, vectorization,
  unroll,
- eight fixed-budget random-search trials, retaining the best episode.

All pass-policy methods use the same environment, reward, stop/budget semantics,
LLVM version, source, deterministic input, and candidate measurement.

## Benchmark and split policy

Training: local matrix multiply, local Jacobi stencil, and vector reduction.

Validation: insertion sort.

Test: Fibonacci dynamic programming and prime counting.

External generalization: PolyBench/C Jacobi-2D and MiBench qsort-small.

The external repositories are fetched by commit:

- PolyBench/C 4.2.1:
  `3e872547cef7e5c9909422ef1e6af03cf4e56072`
- MiBench:
  `0f3cbcf6b3d589a2b0753cfb9289ddf40b6b9ed8`

Upstream code stays outside source control under ignored `benchmarks/vendor/`.

## Measurement

Normalization requires only one run because its purpose is fixed-state
extraction after one transformation. Training, ablations, final evaluation,
and direct optimization-level baselines use two warmups and twelve timed runs
with the median. Training and evaluation therefore share measurement
semantics.

Timing separates:

- pass execution,
- bitcode-to-executable compilation,
- deterministic program execution,
- aggregate search/cumulative compiler work,
- offline model training,
- policy inference.

Differential correctness compares stdout and exit code. It is intentionally not
described as proof of semantic equivalence.

## Raw-data and reproducibility boundaries

Results and evaluation transitions are JSONL; checkouts/checkpoints are JSON;
CSV and SVG files are derived from saved raw files. The study manifest records
config hashes, Git revision, platform, versions, selected seeds, and actual
training wall time. Plot generation never reruns a benchmark.
