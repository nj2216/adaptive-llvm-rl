# Budget-Aware Learned LLVM Phase Ordering

## Abstract

Compiler pass order can materially affect runtime, code size, and compilation
cost, but a fixed optimization pipeline cannot adapt to every program. This
paper evaluates learned phase ordering under an explicit compiler-time budget
and compares PPO, DQN, Double DQN, random-forest outcome prediction, and a
linear contextual bandit against LLVM levels, fixed heuristics, greedy
selection, and random search. The protocol reports O0-normalized runtime reward
separately from search cost, uses validation-only checkpoint and reward
selection, and preserves every candidate's correctness and cost accounting.
External suites are reported separately from local held-out workloads.

**Artifact status:** this is a reproducible paper draft. Revised-experiment
results are intentionally absent because the corresponding experiment has not
completed; no table, claim, or confidence interval in this draft should be
treated as a final empirical result.

## 1. Introduction

LLVM's `-O2`, `-O3`, and `-Oz` pipelines are useful general-purpose policies,
but phase ordering is combinatorial and interactions are program dependent.
Repeated or alternative orderings can improve one objective while regressing
another. The practical question is therefore not only whether a method can
find a faster candidate, but whether it can do so within a bounded online
compiler budget and generalize beyond its training corpus.

Our evaluation distinguishes four costs that are commonly conflated:
optimization-pass execution, candidate compilation, executable execution for
measurement, and final code generation. Search is constrained by the first
two; final code generation is reported separately. All speedups use a single
O0 reference measurement under the same harness and deterministic correctness
check.

## 2. Background

The compiler starts from unoptimized LLVM bitcode and applies an ordered
sequence of New Pass Manager passes. At each decision point the controller sees
static IR structure, the previous optimization state, pass history, remaining
search budget, and pass outcomes. A terminal action freezes the best verified
candidate. Invalid IR and output mismatches are rolled back and counted rather
than silently ignored.

LLVM phase ordering differs from a conventional finite-horizon game: each
action performs real compilation and evaluation, the state transition depends
on the complete prior sequence, runtime measurement is noisy, and the budget
is a wall-clock resource rather than an action count.

## 3. Related Work

MLGO [1] demonstrates deployment-oriented ML-guided compiler decisions in LLVM,
notably learned inlining for size. It establishes the importance of coupling a
model to compiler infrastructure and measuring compile-time effects, but it
targets a production inlining decision rather than a budget-constrained pass
sequence chosen online.

AutoPhase [2] applies policy gradient and DQN to phase ordering for
high-level-synthesis targets. It uses IR features and pass history and compares
learning with greedy, random, and evolutionary search. Its objective and
measurements are circuit-oriented, whereas this study measures native
executable runtime and explicitly enforces compiler-time budgets.

POSET-RL [3] studies joint execution-time and code-size phase ordering in LLVM,
using structured action dependencies and DQN. Its design supports the view that
action representation and dependence structure matter. This study instead
keeps individual passes as actions to expose repeated-action and stopping
behavior under four time budgets.

CompilerGym [4] provides reusable compiler optimization environments and
shows the value of stable APIs for compiler AI research. This artifact uses a
small native environment to retain direct ownership of runtime measurement,
differential correctness, and compilation accounting.

OpenTuner [5] treats autotuning as a multi-technique, multi-objective search
problem and dynamically allocates trials across search methods. It is relevant
evidence that search budget allocation should be compared by actual trials and
time rather than assuming one fixed algorithm is universally best.

The novelty claim is deliberately narrow: this work contributes a
reproducible, validation-isolated comparison of deep RL and two smaller
learning methods under identical measured compiler-time budgets. It does not
claim the first ML compiler, first phase-ordering agent, or a general
replacement for LLVM's production pipelines.

## 4. Problem Formulation

For program \(p\), an action sequence \(a\) produces a verified candidate with
runtime \(T_p(a)\). The search incurs actual compiler cost

\[
C_p(a)=\sum_i C_{\mathrm{compile},i}.
\]

The constrained objective is

\[
\min_a T_p(a) \quad \text{subject to } C_p(a) \le B.
\]

The primary learning signal is linear O0-normalized runtime improvement:

\[
R_{\mathrm{runtime}} =
\frac{T_{\mathrm{O0}}-T_{\mathrm{candidate}}}{T_{\mathrm{O0}}}.
\]

Compilation and code-size terms may be studied in ablations, but they remain
separately reported quantities rather than being used as a substitute for the
budget constraint.

## 5. Proposed Method

The state contains program-structure, control-flow, memory, arithmetic,
optimization-history, search-state, and compiler-feedback features.
Numerical state normalization is fit only on training programs. Search
methods share the same action set, reference, candidate verification, budget
accounting, and output schema.

PPO, replay DQN, and Double DQN are trained in short, medium, and longer
stages. Checkpoints are scored only on validation programs, and the chosen
checkpoint is copied to a frozen directory before any test or external
evaluation. A random forest predicts observed optimization reward from
state/action pairs. A linear contextual bandit maintains a ridge-regularized
linear value estimate per action and uses uncertainty during training.

## 6. Experimental Setup

The catalog target is 22 unique source sets: ten training, four validation,
six local test, and two external programs. Local workloads cover dense linear
algebra, stencils, reductions, integer sorting, control flow, streaming,
dynamic programming, graphs, particle simulation, and integrity checking.
External PolyBench/C and MiBench results are emitted separately.

Every search method is evaluated at 0.1, 0.25, 0.5, and 1.0 seconds of actual
aggregate candidate compiler time. Candidate counts are retained as an
explanatory variable, not as a proxy for time. Comparisons include O0, O2, O3,
Oz, fixed heuristic order, random pass selection, greedy selection,
budget-matched random search, a validation-selected fixed sequence, PPO, DQN,
Double DQN, random forest, and contextual bandit.

Training and reward selection use five independent seeds. The run manifest
records source, benchmark, configuration, plugin, toolchain, platform, and Git
revision hashes. Failed transformations and invalid outputs remain in the
raw candidate log.

## 7. Results

Final result generation is driven from JSONL artifacts:

1. per-program speedup and aggregate geometric means;
2. 95% deterministic bootstrap confidence intervals;
3. exact paired tests against O2 with Holm correction;
4. effect sizes, invalid-candidate rates, and correctness;
5. runtime medians, variability, and absolute savings;
6. actual search compiler time and final code-generation time;
7. workload-family and external-suite generalization.

The revised JSONL records have not yet been produced. Therefore no empirical
ranking or significance claim is made in this draft.

## 8. Ablation Study

The ablation matrix covers dynamic versus static IR features, pass history,
action set, search budget, runtime-only reward, runtime plus compilation
penalty, runtime plus size penalty, runtime plus both penalties, and the
early-termination bonus. Each reward variant uses five independent seeds and
is selected from validation outcomes before test evaluation.

## 9. Discussion

Three threats dominate interpretation. First, runtime measurement noise can
mask small effects, so the protocol reports medians and variability over
repeated executions and uses workload scaling instead of relaxing its
stability threshold. Second, corpus design can favor methods that memorize
workload families; leave-one-family-out and external-suite reporting are kept
separate. Third, measured compiler budgets are hardware dependent, so raw
seconds and toolchain hashes must accompany all comparisons.

The learned agents are shallow and the action set is intentionally small.
Consequently, the study can answer whether the learning methods help within
this controlled search space, not whether they replace full LLVM pipelines.
The constrained budget can slightly overshoot when a candidate compilation
finishes after the latest permitted start; actual aggregate overshoot is
therefore always reported and must be checked before interpreting an advantage.

## 10. Conclusion and Artifact Status

The implemented artifact separates objectives, costs, validation-based model
selection, held-out evaluation, and statistical reporting. Final empirical
conclusions require successful completion of the corpus, integration tests,
multi-seed training, all budgets, generalization, ablations, and statistical
analysis. This draft will be updated only from those generated records.

## References

[1] Trofin, M., et al. "MLGO: A Machine Learning Guided Compiler Optimizations
Framework." 2021. https://arxiv.org/abs/2101.04808

[2] Huang, Q., et al. "AutoPhase: Compiler Phase-Ordering for HLS with Deep
Reinforcement Learning." 2019. https://arxiv.org/abs/1901.04615

[3] Jain, S., et al. "POSET-RL: Phase Ordering for Optimizing Size and
Execution Time using Reinforcement Learning." 2022.
https://arxiv.org/abs/2208.04238

[4] Cummins, C., et al. "CompilerGym: Robust, Performant Compiler Optimization
Environments for AI Research." CGO 2022.
https://doi.org/10.1109/CGO53902.2022.9741258

[5] Ansel, J., et al. "OpenTuner: An Extensible Framework for Program
Autotuning." PACT 2014. https://doi.org/10.1145/2628071.2628092
