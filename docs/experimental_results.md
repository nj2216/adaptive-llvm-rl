# Experimental Results

## Scope and interpretation

All numbers below come from saved JSONL records generated on one Ubuntu
24.04 host with two vCPUs and LLVM 18.1.3. Main evaluation uses five independent
agent seeds, one validation program, two test programs, and two external-suite
programs. Training and evaluation each use one warmup and three timed runs.
The manifest ties the run to commit
`573621380bce9a974861065f87483912ecacb57e` and records source, configuration,
benchmark, plugin, and tool hashes. These are honest pilot-scale results; the
corpus and training length are too small for publication-grade population
claims.

## Main comparison

**Historical-data warning:** these rows came from a five-program pilot where
`llvm-O0` and each method used separate one-shot reference timings. Consequently
`llvm-O0` appears as 0.833x and the table is not valid evidence for the revised
measurement protocol. It is retained only as an audit of the pilot. The current
evaluator writes one repeated-median `-O0` reference per program, reuses it for
every method, and records its samples in `shared_o0_references.jsonl`, so the
new `llvm-O0` value is exactly 1.0x by construction.

The historical table is derived from `reports/summary.csv`.

| Method | Geometric-mean speedup | 95% bootstrap CI | Mean size reduction | Median compile time (s) | Mean candidate evaluations |
|---|---:|---:|---:|---:|---:|
| llvm-O0 | 0.833 | 0.609–1.139 | 0.0000 | 0.0548 | 1.00 |
| llvm-O2 | 1.433 | 1.012–2.271 | -0.0003 | 0.0584 | 1.00 |
| llvm-O3 | 1.300 | 0.758–2.231 | -0.0003 | 0.0620 | 1.00 |
| llvm-Oz | 1.625 | 1.007–2.832 | -0.0003 | 0.0613 | 1.00 |
| random pass selection | 1.164 | 1.040–1.295 | -0.0006 | 0.0538 | 4.56 |
| heuristic fixed order | 1.320 | 1.056–1.656 | -0.0014 | 0.0523 | 6.00 |
| fixed-budget random search | 1.355 | 1.081–1.733 | -0.0202 | 0.0505 | 47.84 |
| PPO | 1.119 | 1.067–1.157 | -0.0004 | 0.0507 | 5.20 |
| DQN | 1.155 | 1.048–1.281 | -0.0095 | 0.0504 | 6.00 |
| Double DQN | 1.233 | 1.095–1.374 | -0.0097 | 0.0514 | 6.00 |

All 170 final summary records were verifier- and differential-test-correct.
The raw baseline and agent candidate logs retain 1,895 pass attempts; 1,890
were measured successfully and five failed safely. All 200 random-search trial
summaries are also retained, rather than only the winner. Executable-size
effects were essentially zero or slightly negative, reflecting ELF alignment:
the constrained pass set rarely changed final allocated file bytes.

## Statistical comparison

Paired by program, PPO, DQN, and Double DQN had mean speedup differences from
`-O2` of -0.492, -0.449, and -0.368 respectively. Exact two-sided Wilcoxon
signed-rank p-values were 0.625, 0.8125, and 0.8125; all Holm-adjusted p-values
were 1.0 after including the size comparisons. The study therefore
does not demonstrate a significant RL advantage or disadvantage at this
scale.

Size p-values were 1.0 and effect sizes were small-to-negligible. The only
defensible speed result is that fixed optimization levels and fixed search
performed more strongly than the short-trained learned policies on this
specific corpus.

## Generalization

| Region | PPO | DQN | Double DQN | O2 |
|---|---:|---:|---:|---:|
| Held-out local (3 programs) | 1.113 | 1.094 | 1.245 | 1.496 |
| External PolyBench/MiBench (2) | 1.129 | 1.252 | 1.216 | 1.344 |

The models trained on local sources did not overcome `-O2` when moved to
external program identities. The external speedups are positive over `-O0`,
but they are not evidence of cross-benchmark superiority.

## Search and training cost

- Mean total search compiler time per program: about 0.431 s PPO, 0.500 s DQN,
  0.510 s Double DQN. The median winning-prefix generation costs were 0.084 s,
  0.078 s, and 0.082 s respectively.
- Fixed-budget random search: 10.350 s mean total search time, 47.84
  evaluations, and a median winning-prefix generation cost of 0.082 s.
- Five-seed offline training wall time: 58.26 s PPO, 60.04 s DQN, and 61.21 s
  Double DQN; total 179.51 s.
- Mean policy inference time per evaluated episode: 2.52 ms PPO, 1.58 ms DQN,
  1.55 ms Double DQN.

Compilation cost is not mixed with runtime or offline training in the reward.
The search total is separately retained.

## Ablations

Each value below is a geometric mean across three held-out local programs from
one exploratory seed and six training episodes. These are directional only.

| Variant | Geometric-mean speedup |
|---|---:|
| Dynamic/full | 1.037 |
| Static features | 1.007 |
| No pass history | 1.000 |
| Runtime-only weights | 1.035 |
| Size-only weights | 1.000 |
| No compilation penalty | 1.130 |
| Short budget | 1.000 |
| Reduced action set | 1.000 |

No ablation is statistically powered. The no-compilation-penalty variant
happened to exceed dynamic/full in this single seed, while several variants
returned 1.000. The result does not establish a robust RQ1 or RQ3 answer and
may reflect short-run policy selection and timing noise.

## Pareto frontier

The data-derived two-objective frontier contains only `llvm-O0` and `llvm-Oz`.
Their size difference is tiny compared with ELF alignment granularity, so this
is not a meaningful multi-objective gain.

## Generated figures

![Performance](../reports/figures/performance.svg)

![Executable size](../reports/figures/size_reduction.svg)

![Compilation time](../reports/figures/compilation_time.svg)

![Training curves](../reports/figures/training_curves.svg)

![Pareto frontier](../reports/figures/pareto.svg)

![Ablations](../reports/figures/ablations.svg)
