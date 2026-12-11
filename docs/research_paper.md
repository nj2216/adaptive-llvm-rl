# Does LLVM Pass Selection Require Reinforcement Learning?

## Abstract

Compiler phase ordering can improve executable performance, but learned
sequential policies incur training, measurement, and compiler-search costs.
This study compares PPO, DQN, Double DQN, a random forest, a contextual bandit,
greedy search, random search, fixed heuristics, and LLVM optimization levels on
22 source-identity-separated C programs. The design uses one shared repeated
`-O0` median per program, 10 independent seeds, 12 timed repetitions, four
aggregate compiler-time budgets, and leave-one-workload-family-out testing.
Reward and checkpoint selection use validation programs only; test and external
programs are evaluated after selection is frozen. This document is linked to
machine-generated CSV/SVG reports and must be updated from those records rather
than manually entered values.

**Current result status:** baseline and measurement methodology are implemented
and verified. Final conclusions are intentionally withheld until the revised
JSONL campaign is complete. The historical five-program results are not used as
evidence for this paper.

## 1. Introduction

LLVM's standard optimization pipelines are effective broad-purpose policies,
but interactions between optimization passes can make program-specific
ordering useful. The scientific question is not merely whether a learned agent
can beat `-O0`. It is whether its performance justifies the additional
sequential-learning machinery once random and greedy search receive the same
compiler-time budget, and once a fixed discovered sequence is tested on unseen
programs.

We test four claims with controlled measurements:

1. program-aware pass selection can improve runtime over a shared `-O0`
   reference without violating correctness;
2. RL provides value beyond greedy search, random search, random forest, and a
   contextual bandit at equal search budgets;
3. policies transfer across workload families rather than memorizing program
   identities;
4. objective and checkpoint choices remain stable under validation-only reward
   and training-length selection.

## 2. Background

LLVM pass ordering is an NP-hard combinatorial search problem in practical
compiler settings. IR passes can eliminate redundancy, simplify control flow,
move loop-invariant computation, vectorize loops, and change memory behavior.
Those transformations interact: a useful pass can expose later transformations
or make another pass harmful.

PPO and DQN are sequential decision methods. Random forest is a supervised
mapping from current program/pass context to predicted runtime improvement. A
contextual bandit is a one-step reward learner. The comparison intentionally
asks whether temporal credit assignment is needed, rather than assuming it.

## 3. Related Work

MLGO integrates learned models into production LLVM heuristics, notably
inlining-for-size and register allocation. CompilerGym provides broad compiler
environments, datasets, observations, rewards, and actions for AI research.
AutoPhase studies compiler phase ordering with deep reinforcement learning for
HLS and shows that random forests can analyze phase choice. These lines of work
preclude broad novelty claims for ML-guided compilers, compiler RL, or phase
ordering. See [literature_review.md](literature_review.md) for full positioning
and primary references.

This paper's potential contribution is narrower: direct, budget-matched
comparison among RL, search, and simple learners under shared timing references,
with explicit failure accounting and family-holdout generalization.

## 4. Problem Formulation

For each program $p$, all methods share one repeated-median reference runtime

$$
T_{p,O0}=\operatorname{median}(r_{p,O0,1},\ldots,r_{p,O0,12}).
$$

A method $m$ has speedup

$$
S_{p,m}=\frac{T_{p,O0}}{T_{p,m}}.
$$

The search problem is

$$
\min_a T_p(a)
\quad\text{subject to}\quad
C_{search}(a)=\sum_{i=1}^{k} C_{compile,i}(a)\leq B,
$$

for $B\in\{0.1,0.25,0.5,1.0\}$ seconds. Candidate count is recorded but is not a
substitute for $C_{search}$. Final artifact generation compilation is recorded
separately.

Incremental runtime reward is normalized by the shared baseline:

$$
R_{runtime,t}=\frac{T_{t-1}-T_t}{T_{O0}}.
$$

Compilation cost is penalized separately as a validated fraction of the search
budget. Code size and early termination are controlled reward variants, not
silently mixed into the reported runtime metric.

## 5. Proposed Method

### 5.1 State

The 23 dynamic IR features cover instruction, block, loop, CFG, branch, load,
store, arithmetic, comparison, integer, floating-point, vector, and call
characteristics. The policy state also contains IR deltas, pass counts,
previous action, step and budget state, candidate count, failure rate, last pass
success/change/cost, optimization-remark count, and last candidate correctness. Numerical values are
normalized with statistics fitted on training identities only.

### 5.2 Actions and correctness

The action space contains `instcombine`, `simplifycfg`, `gvn`, `licm`,
`loop-unroll`, `loop-vectorize`, `sroa`, and STOP. Every transformed module is
verified; every linked executable is checked for exit code, stdout, stderr, and
runtime samples. Failed actions and invalid candidates are rolled back and
included in compiler cost and failure-rate reports.

### 5.3 Learned methods

PPO, replay DQN, and Double DQN are compared under identical observations,
actions, passes, and budgets. The pure-Python random forest is trained to predict
runtime-improving pass actions from transition contexts. The contextual bandit
fits one online linear reward estimate per action and uses confidence exploration
only during training. All models use training transitions; validation selects
reward and checkpoints; test and external evaluation happen after freezing.

## 6. Experimental Setup

### 6.1 Programs

The catalog contains 10 train, 4 validation, 6 test, and 2 external identities:
22 total. Six workload families cover dense numerical, integer-array,
control/search, recurrence, irregular memory, and small-overhead behavior.
Primary source hashes are unique across identities. Per-program metadata and
measured structural features are generated in
[../reports/benchmark_catalog.csv](../reports/benchmark_catalog.csv).

### 6.2 Measurement

The runner uses 2 warmups and 12 timed samples, pins child processes to an
allowed CPU, randomizes evaluation order, and records CPU model, affinity,
frequency, load, and thermal state at the beginning and end. The primary runtime
statistic is median; variability is median absolute deviation, with min/max and
coefficient of variation retained as diagnostics. Hardware-counter status is
probed and recorded rather than assumed available.

### 6.3 Baselines

The comparison methods are LLVM `-O0`, `-O2`, `-O3`, `-Oz`, a fixed heuristic,
random pass selection, greedy pass selection, aggregate-budget random search,
the best training-discovered fixed sequence, random forest, contextual bandit,
PPO, DQN, and Double DQN.

### 6.4 Selection

Reward variants and 12/24/48-episode checkpoints are selected using only
validation programs. Five seeds are used in the initial reward sweep, and 10
seeds are used for the main study. Selected reward and model manifests are
written before held-out evaluation.

## 7. Results

All values for this section are generated by
[../evaluation/statistical_analysis.py](../evaluation/statistical_analysis.py)
and figures by [../evaluation/generate_figures.py](../evaluation/generate_figures.py).

- Runtime speedup: `reports/runtime_speedup.svg` after final generation.
- Search-budget trade-off: `reports/search_budget.svg`.
- Training convergence: `reports/training_convergence.svg`.
- Generalization: `reports/generalization.svg`.
- Reward ablation: `reports/reward_ablation.svg`.
- Per-program behavior: `reports/per_program.svg`.
- Compilation overhead: `reports/compilation_overhead.svg`.

**Required final interpretation:** report geometric means and 95% bootstrap
intervals over programs, per-program and per-seed results, failures, invalid
candidates, absolute runtime savings, and paired tests. Do not base claims on
the best seed. Replace this status paragraph only from completed JSONL-derived
reports.

## 8. Ablation Study

The reward matrix compares runtime-only, runtime plus compilation, runtime plus
size, full runtime/compilation/size, compilation-penalty weights, and an early
termination incentive. Feature ablations separately test dynamic features and
pass history. The selection algorithm prefers validation speedup with failure
rate as a tie-breaker and is frozen before test evaluation.

## 9. Discussion

The key interpretive risk is that a sequence-learning policy can be no better
than a reusable fixed sequence, greedy local search, or a context-only predictor.
A negative result against those methods would indicate that the study's benefit
comes from search rather than sequential credit assignment.

Other limitations include the 22-program scale, restricted pass action set,
one deterministic input per program, short per-run timings, ELF alignment
masking code-size effects, and the inability to collect hardware counters on a
host where `perf_event_paranoid` denies access. Differential correctness is not
formal semantic equivalence.

## 10. Conclusion

The codebase establishes a reproducible framework for answering whether
compiler pass selection requires reinforcement learning. Final conclusions must
be limited to the completed 10-seed, family-stratified study and must remain
negative or inconclusive when confidence intervals, paired tests, and simpler
baselines do not support a stronger claim.
