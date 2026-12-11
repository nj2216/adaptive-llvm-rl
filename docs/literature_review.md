# Literature Review and Positioning

## Scope

This review compares the project with deployed ML-guided LLVM optimization,
phase-order search, compiler-environment infrastructure, and simpler learned
predictors. It is a positioning review, not a novelty claim by itself. Final
paper claims must be checked again after revised results and any search of
subsequent work.

## MLGO

Trofin et al. introduced MLGO as a framework for integrating learned models
into industrial LLVM compiler decisions. Its inlining-for-size case study used
Policy Gradient and Evolution Strategies, reported up to a 7% reduction against
LLVM `-Oz`, and demonstrated a model trained on one corpus transferring to
multiple real-world targets. LLVM documentation currently describes MLGO as
replacing heuristics for inlining and register allocation, with corpus
extraction, feature logging, interactive training, and embedded/release-mode
inference facilities.

AMO-LLVM is narrower and not an MLGO reimplementation. MLGO studies individual
compiler decisions embedded in production passes, while this repository
searches sequences of existing LLVM pass actions and measures real executable
runtime. AMO-LLVM therefore competes methodologically with phase-order search
and must not claim MLGO's production integration or cross-corpus maturity.

- M. Trofin et al., “MLGO: a Machine Learning Guided Compiler Optimizations
  Framework,” arXiv:2101.04808, 2021.
  https://arxiv.org/abs/2101.04808
- LLVM Project, “Machine Learning - Guided Optimization (MLGO).”
  https://llvm.org/docs/MLGO.html

## AutoPhase and compiler phase ordering

AutoPhase formulates high-level-synthesis phase ordering as a sequential
reinforcement-learning problem and combines deep RL with random-forest
analysis. Its authors explicitly identify phase ordering as the NP-hard task of
choosing a sequence rather than replacing one local heuristic. This is the
closest conceptual line to AMO-LLVM, but AutoPhase targets HLS quality and uses
a different compiler, workload, feature representation, and evaluation scale.

The practical lesson for this study is that random forest and RL are not
mutually exclusive labels. A strong experimental design must test whether a
classifier or contextual policy captures enough action/context information
without the sequential RL machinery. AMO-LLVM therefore includes random forest
and contextual-bandit baselines under the same data split and search budget.

- Q. Huang et al., “AutoPhase: Juggling HLS Phase Orderings in Random Forests
  with Deep Reinforcement Learning,” arXiv:2003.00671, 2020.
  https://arxiv.org/abs/2003.00671
- A. Haj-Ali et al., “AutoPhase: Compiler Phase-Ordering for High Level
  Synthesis with Deep Reinforcement Learning,” arXiv:1901.04615, 2019.
  https://arxiv.org/abs/1901.04615

## CompilerGym

CompilerGym provides reusable production-compiler environments, datasets,
observation spaces, action spaces, reward definitions, and fault-tolerant
logging. The accompanying paper emphasizes reducing the engineering barrier,
large optimization spaces, efficiency, and reproducibility. Its API and data
scale are substantially broader than this repository.

AMO-LLVM's reason to maintain a local environment is experimental control:
each pass candidate is linked and timed directly; one repeated `-O0` reference
is shared per program; search compiler time is recorded independently from final
program compilation; and failed candidates are retained. It should be presented
as a controlled study harness, not as a replacement for CompilerGym's breadth.
CompilerGym remains the natural platform for external replication or scale-up.

- C. Cummins et al., “CompilerGym: Robust, Performant Compiler Optimization
  Environments for AI Research,” arXiv:2109.08267, 2021.
  https://arxiv.org/abs/2109.08267
- CompilerGym project documentation.
  https://compilergym.com/

## Search and budget-aware comparison

Classical iterative and genetic compiler tuning established that fixed
pipelines leave useful phase-order space unexplored. AutoPhase and CompilerGym
subsequently made learned sequential policies practical in experimental
settings. However, superior reported reward is not sufficient evidence for a
learned policy if random or greedy search receives a larger compiler-time
budget, a different candidate count, or a different baseline measurement.

The revised study therefore fixes $C_{search}=\sum C_{compile,i}$ and compares
policies at 0.1, 0.25, 0.5, and 1.0 seconds. Candidate count is diagnostic only.
The final program's generation compilation is reported separately. This
addresses a common confound between pass-search policy quality and unequal
search effort, but it does not claim a new theoretically optimal budgeted
search algorithm.

## Simpler models

MLGO, AutoPhase, and compiler benchmark infrastructure all support a key
falsifiable question: does the next pass need a sequential RL policy, or can a
context-only model predict useful actions? The random forest predicts whether
an action improves runtime from current IR, compiler-feedback, and pass-history
features. The contextual bandit fits a separate linear reward model for each
action. Both are intentionally dependency-light and use the same training
identities, normalization, validation split, test split, and compiler-time
budgets as RL.

A result where PPO/DQN do not exceed these models is informative, not a failure
to hide. It would reduce the case for reinforcement learning in this restricted
pass-ordering setting.

## Novelty boundary

Potential contributions are limited to the conjunction of:

1. direct executable timing with one shared repeated baseline;
2. candidate-failure and aggregate compiler-budget accounting;
3. direct comparison of RL, search, random forest, contextual bandit, and fixed
   discovered sequences on identical programs;
4. leave-one-workload-family-out transfer evaluation.

No contribution claim should be made for sequential pass selection itself,
dynamic IR features themselves, or compiler-optimization RL in general. Those
ideas predate this project in MLGO, AutoPhase, CompilerGym, and broader phase
ordering literature. The final paper must describe the implementation as a
controlled comparative study unless the measured results and a current
literature check support a narrower claim.
