# Research Paper Outline

## Working title

**Adaptive Multi-Objective LLVM Compiler Optimization Through Dynamic
Intermediate Representation Analysis and Comparative Reinforcement Learning**

## Abstract

State the compiler-first problem, the 23-feature closed-loop state, measured
runtime/size/compile-cost reward, PPO/DQN/Double DQN comparison, LLVM 18.1.3,
five seeds, and actual negative result. Avoid language such as "improves"
unless it is paired with the relevant baseline and interval.

## 1. Introduction

- Fixed optimization levels trade generality for fixed pipelines.
- Phase-ordering outcomes depend on the program and previous passes.
- Research questions from the plan.
- Main contribution framing: a controlled, reproducible system and comparison,
  not first use of RL, multi-objective reward, or dynamic IR features.

## 2. Background and Related Work

### MLGO

Trofin et al., *MLGO: a Machine Learning Guided Compiler Optimizations
Framework* (arXiv:2101.04808, 2021). ML policy is integrated into LLVM
heuristics such as inlining, using call-site/module features and a native-size
reward. It is an in-compiler supervised/RL optimization framework, not a
general per-pass MDP:
<https://arxiv.org/abs/2101.04808>. LLVM's official overview:
<https://llvm.org/docs/MLGO.html>.

### AutoPhase

Huang et al., *AutoPhase: Juggling HLS Phase Orderings in Random Forests with
Deep Reinforcement Learning* (arXiv:2003.00671, MLSys 2020). This work is a
precedent for RL phase ordering, static IR features/pass history, and PG/PPO
families:
<https://arxiv.org/abs/2003.00671>.

### POSET-RL

Jain, Andaluri, VenkataKeerthy, and Upadrasta, *POSET-RL: Phase ordering for
Optimizing Size and Execution Time using Reinforcement Learning*, ISPASS 2022,
DOI 10.1109/ISPASS55109.2022.00012. It uses Double DQN, current IR2Vec states,
Oz-derived pass groups, and size plus estimated throughput:
<https://arxiv.org/abs/2208.04238>.

This is a close precedent. Dynamic state, DDQN, and multi-objective phase
ordering must not be claimed as new. The present project differs in compiler
version, direct measured runtime/binary size/compile cost, an explicit
PPO/DQN/DDQN comparison, and verifier/differential correctness records.

### CompilerGym

Cummins et al., *CompilerGym: Robust, Performant Compiler Optimization
Environments for AI Research*, CGO 2022, DOI
10.1109/CGO53902.2022.9741258:
<https://arxiv.org/abs/2109.08267>.
CompilerGym is the most direct environment precedent. It offers LLVM pass
actions, Autophase/InstCount/graph observations, code-size rewards, and
benchmark datasets. AMO-LLVM uses LLVM 18, direct candidate measurement, and
per-step C++ feature extraction rather than its service.

### Coreset-NVP and CompilerDream

Liang et al., *Learning Compiler Pass Orders using Coreset and Normalized
Value Prediction*, PMLR 202 (ICML 2023):
<https://proceedings.mlr.press/v202/liang23f.html>. It uses reusable sequence
coresets and a learned value model and is a relevant warning about
generalization in per-pass RL.

Deng et al., *CompilerDream: Learning a Compiler World Model for General Code
Optimization*, KDD 2025, DOI 10.1145/3711896.3736887:
<https://arxiv.org/abs/2404.16077>. It is model-based RL for the code-size
objective and a useful recent search/model-based baseline.

### GRACE and Compiler-R1

Pan et al., *GRACE: Cluster-Specific Sequence Reuse for Compiler
Auto-Tuning* (arXiv:2510.13176, 2025):
<https://arxiv.org/abs/2510.13176>. GRACE is evolutionary/representation-based
autotuning, not RL; it is relevant as a lower-search-cost non-RL comparator.

Pan et al., *Compiler-R1: Towards Agentic Compiler Auto-tuning with
Reinforcement Learning* (NeurIPS 2025; arXiv:2506.15701):
<https://arxiv.org/abs/2506.15701>. It uses LLM-mediated tool calls and
whole-sequence generation. PPO is applied to a different token/tool action
space; there is no direct DQN-family equivalence.

### Verification caveat

The research environment could not directly retrieve all publisher pages.
Primary arXiv/project URLs and stable DOI metadata were recorded where
available. Before submission, recheck page ranges, any poster-only claims,
authors, and late/post-2025 publication status against publisher pages. This
paper outline does not inherit an unverified novelty claim.

## 3. Positioning and problem formulation

Potential defensible scope: "a controlled LLVM 18 framework evaluating
PPO/DQN/DDQN under common dynamic measured-state and compile-cost semantics."
Phrase this as a gap not previously found in the cited sample, not as a
universal first.

## 4. System and feature extraction

Describe the plugin, schema, 64-value state, action pipelines, timeouts,
verifier, rollback, best candidate, and measurement separation. Cite
`docs/system_architecture.md`.

## 5. Reward and algorithms

Provide weighted log reward, default weights, DQN and Double DQN targets, PPO
objective, equal network capacity, and seed/search controls. Explain why
Double DQN is distinct from an assumed DQN library default.

## 6. Experimental setup

Document host, LLVM 18.1.3, program identity splits, PolyBench/MiBench
acquisition, direct baselines, warmup/repeats, median, five seeds, 12 training
episodes, and raw data.

## 7. Results

Report the main 10-method table, correctness, code-size ELF limitation,
candidate evaluation/search cost, training and inference cost, exact paired
tests and Holm correction.

Primary result: learned methods improved over the unoptimized reference but
did not improve on LLVM `-O2`; no paired RL comparison was significant.
Fixed-budget random search had a stronger measured speedup at roughly 48
candidate evaluations. All 200 search trials and 1,889 baseline/agent pass
attempts are retained as raw records, including rejected failures.

## 8. Ablation and generalization

Report static/dynamic, history, reward weights, compile penalty, action set,
and budget as one-seed exploratory evidence. Report PolyBench/MiBench external
evaluation explicitly as cross-benchmark and negative relative to `-O2`.

## 9. Discussion

Possible explanations: short training, tiny 24-hidden network, restricted
passes, sub-millisecond timing noise, strong production pipelines, sparse
pass rewards, ELF size granularity. Do not claim the causal explanations were
isolated.

## 10. Threats, limitations, conclusion

Use `docs/limitations.md`. Conclude with reproducibility and negative-result
value. Future work: longer runs, richer benchmark set, cBench acquisition,
affinity/pinning, larger fixed networks, more timing repetitions, CPU-specific
targets, object/text metrics, and more-seed ablations.

## Artifact index

- Raw main: `experiments/results/`
- Training: `experiments/logs/`
- Transitions: `experiments/transitions/`
- Models: `experiments/checkpoints/`
- Statistics: `reports/*.csv`
- Figures: `reports/figures/*.svg`
- Reproduction: `README.md`
