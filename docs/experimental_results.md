# Experimental Results

## Scope and interpretation

All numbers below come from saved JSONL records generated on one Ubuntu
24.04 host with two vCPUs and LLVM 18.1.3. Main evaluation uses five independent
agent seeds, one validation program, two test programs, and two external-suite
programs. Each candidate has one warmup and three timed runs. These are
honest pilot-scale results; the corpus and training length are too small for
publication-grade population claims.

## Main comparison

Speedups use the corresponding freshly measured `-O0` execution as reference.
The table is derived from `reports/summary.csv`.

| Method | Geometric-mean speedup | 95% bootstrap CI | Mean size reduction | Median compile time (s) | Mean candidate evaluations |
|---|---:|---:|---:|---:|---:|
| llvm-O0 | 1.046 | 0.929–1.150 | 0.0000 | 0.0660 | 1.00 |
| llvm-O2 | 1.427 | 0.974–1.929 | -0.0003 | 0.0742 | 1.00 |
| llvm-O3 | 1.349 | 1.020–1.838 | -0.0003 | 0.0846 | 1.00 |
| llvm-Oz | 1.363 | 0.869–2.041 | -0.0003 | 0.0779 | 1.00 |
| random pass selection | 1.100 | 1.024–1.182 | -0.0004 | 0.0500 | 4.56 |
| heuristic fixed order | 1.257 | 1.044–1.605 | -0.0013 | 0.0501 | 6.00 |
| fixed-budget random search | 1.358 | 1.167–1.630 | -0.0104 | 0.0503 | 47.84 |
| PPO | 1.082 | 1.025–1.155 | -0.0004 | 0.0502 | 5.60 |
| DQN | 1.081 | 1.019–1.158 | -0.0095 | 0.0512 | 5.44 |
| Double DQN | 1.078 | 1.020–1.164 | -0.0001 | 0.0498 | 5.40 |

All 170 records were verifier- and differential-test-correct. Executable-size
effects were essentially zero or slightly negative, reflecting ELF alignment:
the constrained pass set rarely changed final allocated file bytes.

## Statistical comparison

Paired by program, PPO, DQN, and Double DQN had mean speedup differences from
`-O2` of -0.444, -0.445, and -0.448 respectively. The exact two-sided Wilcoxon
signed-rank p-value was 0.1875 for each speedup comparison; all Holm-adjusted
p-values were 1.0 after including the size comparisons. The study therefore
does not demonstrate a significant RL advantage or disadvantage at this
scale.

Size p-values were 1.0 and effect sizes were small-to-negligible. The only
defensible speed result is that fixed optimization levels and fixed search
performed more strongly than the short-trained learned policies on this
specific corpus.

## Generalization

| Region | PPO | DQN | Double DQN | O2 |
|---|---:|---:|---:|---:|
| Held-out local (3 programs) | 1.041 | 1.078 | 1.046 | 1.280 |
| External PolyBench/MiBench (2) | 1.147 | 1.085 | 1.126 | 1.681 |

The models trained on local sources did not overcome `-O2` when moved to
external program identities. The external speedups are positive over `-O0`,
but they are not evidence of cross-benchmark superiority.

## Search and training cost

- Mean search compiler time per program: about 0.438 s PPO, 0.441 s DQN,
  0.412 s Double DQN.
- Fixed-budget random search: 11.213 s mean search time and 47.84 evaluations.
- Five-seed offline training wall time: 65.41 s PPO, 67.17 s DQN, and 69.07 s
  Double DQN; total 201.66 s.
- Mean policy inference time per evaluated episode: 2.38 ms PPO, 1.35 ms DQN,
  1.33 ms Double DQN.

Compilation cost is not mixed with runtime or offline training in the reward.
The search total is separately retained.

## Ablations

Each value below is a geometric mean across three held-out local programs from
one exploratory seed and six training episodes. These are directional only.

| Variant | Geometric-mean speedup |
|---|---:|
| Dynamic/full | 1.013 |
| Static features | 1.000 |
| No pass history | 1.000 |
| Runtime-only weights | 1.124 |
| Size-only weights | 1.000 |
| No compilation penalty | 1.032 |
| Short budget | 1.046 |
| Reduced action set | 1.000 |

No ablation is statistically powered. Removing the compilation penalty and
using runtime-only weights happened to improve this run, while several
variants learned an immediate-STOP policy and returned 1.000. None of those observations
establishes a robust RQ1 or RQ3 answer; negative and inconclusive outcomes are
reported as such.

## Pareto frontier

The data-derived two-objective frontier contains `llvm-O0`, `llvm-O2`, and
Double DQN. Double DQN's size advantage is essentially numerical noise around
zero. This is not a meaningful multi-objective gain.

## Generated figures

![Performance](../reports/figures/performance.svg)

![Executable size](../reports/figures/size_reduction.svg)

![Compilation time](../reports/figures/compilation_time.svg)

![Training curves](../reports/figures/training_curves.svg)

![Pareto frontier](../reports/figures/pareto.svg)

![Ablations](../reports/figures/ablations.svg)
