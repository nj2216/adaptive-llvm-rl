# Experimental Results

## Scope and interpretation

All numbers below come from saved JSONL records generated on one Ubuntu
24.04 host with two vCPUs and LLVM 18.1.3. Main evaluation uses five independent
agent seeds, one validation program, two test programs, and two external-suite
programs. Training and evaluation each use one warmup and three timed runs.
The manifest ties the run to commit
`92e9bc80fc7e318ddface6bc2a4bc5de38b90edd` and records source, configuration,
benchmark, plugin, and tool hashes. These are honest pilot-scale results; the
corpus and training length are too small for publication-grade population
claims.

## Main comparison

Speedups use the corresponding freshly measured `-O0` execution as reference.
The table is derived from `reports/summary.csv`.

| Method | Geometric-mean speedup | 95% bootstrap CI | Mean size reduction | Median compile time (s) | Mean candidate evaluations |
|---|---:|---:|---:|---:|---:|
| llvm-O0 | 0.950 | 0.850–1.028 | 0.0000 | 0.0507 | 1.00 |
| llvm-O2 | 1.378 | 0.912–2.082 | -0.0003 | 0.0641 | 1.00 |
| llvm-O3 | 1.395 | 0.912–2.148 | -0.0003 | 0.0609 | 1.00 |
| llvm-Oz | 1.464 | 1.055–2.071 | -0.0003 | 0.0589 | 1.00 |
| random pass selection | 1.087 | 1.016–1.179 | -0.0006 | 0.0540 | 4.56 |
| heuristic fixed order | 1.230 | 1.033–1.601 | -0.0011 | 0.0523 | 6.00 |
| fixed-budget random search | 1.260 | 1.060–1.629 | -0.0200 | 0.0514 | 47.84 |
| PPO | 1.164 | 1.103–1.232 | -0.0001 | 0.0515 | 5.20 |
| DQN | 1.217 | 1.113–1.315 | -0.0095 | 0.0508 | 6.00 |
| Double DQN | 1.202 | 1.137–1.277 | -0.0095 | 0.0512 | 5.76 |

All 170 final summary records were verifier- and differential-test-correct.
The raw baseline and agent candidate logs retain 1,889 pass attempts; 1,884
were measured successfully and five failed safely. All 200 random-search trial
summaries are also retained, rather than only the winner. Executable-size
effects were essentially zero or slightly negative, reflecting ELF alignment:
the constrained pass set rarely changed final allocated file bytes.

## Statistical comparison

Paired by program, PPO, DQN, and Double DQN had mean speedup differences from
`-O2` of -0.380, -0.323, and -0.342 respectively. Exact two-sided Wilcoxon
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
| Held-out local (3 programs) | 1.147 | 1.157 | 1.177 | 1.220 |
| External PolyBench/MiBench (2) | 1.191 | 1.313 | 1.240 | 1.654 |

The models trained on local sources did not overcome `-O2` when moved to
external program identities. The external speedups are positive over `-O0`,
but they are not evidence of cross-benchmark superiority.

## Search and training cost

- Mean total search compiler time per program: about 0.436 s PPO, 0.503 s DQN,
  0.495 s Double DQN. The median winning-prefix generation costs were 0.078 s,
  0.151 s, and 0.084 s respectively.
- Fixed-budget random search: 10.213 s mean total search time, 47.84
  evaluations, and a median winning-prefix generation cost of 0.172 s.
- Five-seed offline training wall time: 56.06 s PPO, 60.62 s DQN, and 60.32 s
  Double DQN; total 177.00 s.
- Mean policy inference time per evaluated episode: 2.49 ms PPO, 1.58 ms DQN,
  1.59 ms Double DQN.

Compilation cost is not mixed with runtime or offline training in the reward.
The search total is separately retained.

## Ablations

Each value below is a geometric mean across three held-out local programs from
one exploratory seed and six training episodes. These are directional only.

| Variant | Geometric-mean speedup |
|---|---:|
| Dynamic/full | 1.058 |
| Static features | 1.169 |
| No pass history | 1.092 |
| Runtime-only weights | 1.128 |
| Size-only weights | 1.000 |
| No compilation penalty | 1.064 |
| Short budget | 1.205 |
| Reduced action set | 1.000 |

No ablation is statistically powered. Static features, no history, runtime-only
weights, and the short budget happened to exceed dynamic/full in this single
seed, while size-only and the reduced action set returned 1.000. The result
does not establish a robust RQ1 or RQ3 answer and may reflect short-run policy
selection and timing noise.

## Pareto frontier

The data-derived two-objective frontier contains `llvm-O0`, `llvm-Oz`, and PPO.
All frontier size differences are tiny compared with ELF alignment granularity,
so this is not a meaningful multi-objective gain.

## Generated figures

![Performance](../reports/figures/performance.svg)

![Executable size](../reports/figures/size_reduction.svg)

![Compilation time](../reports/figures/compilation_time.svg)

![Training curves](../reports/figures/training_curves.svg)

![Pareto frontier](../reports/figures/pareto.svg)

![Ablations](../reports/figures/ablations.svg)
