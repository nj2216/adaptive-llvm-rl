# Research Proposal and Implementation Blueprint

## Adaptive Multi-Objective LLVM Compiler Optimization Using PPO, DQN, and Double DQN

**Document purpose:** A self-contained research brief and execution specification that can be handed to a coding/research agent.

**Working project name:** AMO-LLVM (Adaptive Multi-Objective LLVM)

**Target:** A reproducible compiler-systems research prototype and journal-quality experimental study.

**Initial development profile:** Ubuntu Linux, 16 GB RAM, C++ and Python, no dedicated GPU. The design must run on CPU and keep the first prototype small.

---

# 1. Executive summary

This project investigates whether a reinforcement-learning (RL) agent can select LLVM optimization passes dynamically, using updated LLVM Intermediate Representation (IR) features after every pass, and balance three objectives:

1. Program execution time.
2. Generated executable size.
3. Compilation time and optimization overhead.

The study will implement a common LLVM optimization environment and compare three RL algorithms:

- Proximal Policy Optimization (PPO)
- Deep Q-Network (DQN)
- Double Deep Q-Network (Double DQN)

All algorithms must use the same benchmark splits, feature representation, action space, reward definition, compiler version, measurement protocol, and comparable training budgets.

The central hypothesis is not that RL must outperform LLVM `-O2` or `-O3`. It is that adaptive pass selection may find useful program-specific trade-offs, and that the relative strengths of PPO, DQN, and Double DQN can be measured under a controlled, reproducible setting.

A critical research requirement is to distinguish a genuinely new contribution from prior work on compiler phase ordering, ML-guided optimization, and LLVM autotuning. The proposed novelty must be validated through a current literature review and experiments, not assumed.

## Revised experimental design

- Use 22 independent identities initially: 10 train, 4 validation, 6 test, and 2 external programs. Never place a source variant or alternate input from one identity in another split.
- Use 10 main seeds while retaining the original five for continuity. Report raw per-seed and per-program results; use the program as the independent generalization unit and bootstrap geometric-mean confidence intervals over programs.
- Measure 2 warmups and 12 timed runs, report median and variability, randomize method order, pin benchmark children to an allowed CPU, and record CPU, frequency, temperature, load, and affinity. Training and timed evaluation remain sequential.
- Define speedup as \(S_{p,m}=T_{p,O0}/T_{p,m}\). Measure one repeated-median `-O0` reference per program and reuse exactly those samples for every method.
- Compare `-O0`, `-O2`, `-O3`, `-Oz`, fixed heuristic, random search, greedy search, and a best training-discovered sequence under matched compiler-time budgets.
- Optimize runtime under an explicit search-cost constraint, \(\min T_{candidate}\) subject to \(C_{search}\leq B\), for 0.1, 0.25, 0.5, and 1.0 seconds. Keep search compilation and final artifact compilation separate.
- Tune compilation-penalty weights only on validation programs with fixed splits, budgets, and seeds. Evaluate the selected configuration once on test programs.
- Rotate six workload-family holdouts to distinguish transferable policy behavior from program-family memorization.

Before expanding PPO or DQN, compare greedy and random search with a contextual bandit and a Random Forest/XGBoost pass-outcome predictor using the same feature vector and budget. These experiments ask whether sequential RL is necessary rather than assuming it. Candidate labels should predict whether the next pass improves normalized runtime, whether the candidate is valid, and expected compilation cost.

---

# 2. Research title

Recommended working title:

**Adaptive Multi-Objective LLVM Compiler Optimization Through Dynamic Intermediate Representation Analysis and Comparative Reinforcement Learning**

Alternative:

**An Intelligent LLVM Optimization Framework Using PPO, DQN, and Double DQN for Runtime, Code Size, and Compilation-Time Optimization**

Use the first title unless the final contribution changes materially.

---

# 3. Motivation and intuition

Traditional compiler optimization levels such as LLVM `-O2` and `-O3` use predefined optimization pipelines. These pipelines are designed to work well across many programs, but the best sequence of transformations can depend on the structure and behavior of an individual program.

Examples:

- Loop-heavy programs may benefit from loop transformations or vectorization.
- Programs with redundant expressions may benefit from GVN or instruction combining.
- Programs with complex control flow may benefit from CFG simplification.
- Some transformations can reduce runtime while increasing binary size.
- Some transformations can increase compilation time without providing a meaningful runtime improvement.
- The effect of a pass can depend on which passes were applied previously.

The proposed system treats optimization as a sequential decision problem.

At each decision:

1. Read the current LLVM IR.
2. Extract numerical features from that IR.
3. Give the features and optimization history to an RL agent.
4. Let the agent select one legal optimization action or STOP.
5. Apply the selected LLVM pass.
6. Verify the transformed IR.
7. Build and measure the candidate executable.
8. Calculate a reward reflecting runtime, size, and incremental compilation cost.
9. Observe the updated IR features and continue.

The key intuition is **closed-loop optimization**: the agent does not choose a complete fixed pipeline in advance. It observes the consequences of each transformation and adapts its next decision.

The system must retain the best valid candidate encountered during an episode. It must not blindly return the final candidate if a later pass makes the program worse.

---

# 4. Research problem

LLVM's standard optimization pipelines are general-purpose. They cannot guarantee that one fixed pass sequence is best for every program and every combination of runtime, binary-size, and compilation-time objectives.

This project asks:

> Can a dynamic, IR-aware reinforcement-learning policy select LLVM optimization passes in a program-specific sequence that produces useful trade-offs among execution time, executable size, and compilation overhead, while preserving correctness and generalizing to unseen programs?

The project is an empirical investigation. It must report negative or mixed results honestly.

---

# 5. Research questions

- **RQ1:** Does dynamic LLVM IR feature extraction after every pass improve pass selection compared with a static initial feature representation?
- **RQ2:** How do PPO, DQN, and Double DQN compare under the same LLVM optimization environment?
- **RQ3:** Can the proposed framework jointly optimize execution time, executable size, and compilation overhead?
- **RQ4:** Does a policy trained on some programs generalize to programs excluded from training?
- **RQ5:** How much compiler search and measurement overhead is required to obtain the observed results?
- **RQ6:** Does correctness-aware action handling affect optimization quality, reliability, or search cost?

---

# 6. Research objectives

1. Build an LLVM-based environment that can apply one optimization pass at a time.
2. Implement a dynamic feature extractor for LLVM IR.
3. Formulate adaptive pass selection as a finite-horizon Markov Decision Process.
4. Implement PPO, DQN, and Double DQN agents.
5. Define and evaluate a multi-objective reward for runtime, code size, and compilation cost.
6. Establish correctness checks and reproducible performance measurements.
7. Compare the RL agents against LLVM optimization levels and non-RL search baselines.
8. Evaluate generalization to unseen programs and, if feasible, different benchmark families.
9. Publish the implementation, experiment configuration, and result-generation scripts where licensing permits.

---

# 7. Scope and constraints

## 7.1 Initial scope

- Compiler: LLVM/Clang.
- Initial pinned version: LLVM 18.1.8, subject to installation compatibility.
- Frontend language: C initially; C++ can be added after the first prototype.
- LLVM interface: New Pass Manager.
- Integration: C++ LLVM pass/plugin and Python orchestration.
- RL environment: Gymnasium-compatible custom environment.
- RL algorithms: PPO, DQN, Double DQN.
- Initial action set: a small set of LLVM passes plus STOP.
- Initial benchmark: a manageable subset of PolyBench/C.
- Hardware: CPU-only laptop/desktop with 16 GB RAM.
- Initial experiments should be small enough to run without a GPU.

## 7.2 Explicit non-goals for the first prototype

- Do not attempt to optimize every LLVM pass.
- Do not begin with large language models.
- Do not begin with a graph neural network or very large policy.
- Do not claim formal semantic equivalence from LLVM verifier success.
- Do not claim that the RL system is better than `-O3` before testing.
- Do not use benchmark test programs during training or hyperparameter selection.
- Do not mix training time, policy inference time, compilation time, and benchmark execution time into one metric.

---

# 8. Proposed system architecture

The framework consists of the following components.

## 8.1 Input program and baseline preparation

Input a benchmark program and its required input data. Compile a baseline version using a documented LLVM configuration. Preserve the original source, input, compiler flags, target triple, and build metadata.

Generate initial LLVM IR/bitcode using a reproducible command. For example:

```bash
clang -O0 -Xclang -disable-O0-optnone \
  -emit-llvm -c input.c -o input.bc
```

The exact command and flags must be validated for the pinned LLVM version. `-disable-O0-optnone` is used so functions are not marked as unoptimizable by the frontend at `-O0`.

Inspect bitcode when needed:

```bash
llvm-dis input.bc -o input.ll
```

Do not silently change target architecture, CPU flags, link options, or input data between baselines and proposed methods.

## 8.2 Dynamic IR feature extractor

Implement a C++ LLVM analysis pass or equivalent reliable extraction tool. It should emit structured JSON, not just human-readable console text.

The feature extractor is run after every selected transformation.

## 8.3 Pass executor

The pass executor accepts a current bitcode file and an action identifier, applies exactly one configured pass invocation, writes a new bitcode file, and reports:

- Success/failure.
- Pass name and invocation.
- Wall-clock pass execution time.
- Whether IR changed, if measurable.
- Output artifact path.
- LLVM verifier result.
- Error details.

Use a fresh copy or immutable episode input to prevent state contamination across episodes.

## 8.4 Correctness checker

At minimum:

1. Run LLVM IR verification after each pass.
2. Compile the resulting IR.
3. Run deterministic correctness tests against the original program.
4. Compare output, exit status, and relevant observable behavior.

LLVM verification checks IR well-formedness; it does not prove semantic equivalence. Differential tests provide evidence but cannot prove correctness for all possible inputs. Record the limits of the test corpus.

## 8.5 Benchmark runner

Measure the candidate executable using a controlled protocol. Record runtime samples, executable size, compile time, pass time, and environment metadata.

## 8.6 RL engine

Provide a common environment interface to PPO, DQN, and Double DQN. The algorithms must receive identical observations and rewards for equivalent transitions.

## 8.7 Experiment manager

Track every episode, program, seed, compiler configuration, action sequence, metric sample, reward, and artifact identifier. Use machine-readable CSV/JSONL logs.

---

# 9. Markov Decision Process formulation

Represent adaptive optimization as a finite-horizon MDP:

\[
\mathcal{M}=(S,A,P,R,\gamma,H)
\]

where:

- \(S\): state space.
- \(A\): action space.
- \(P\): transition function.
- \(R\): reward function.
- \(\gamma\): discount factor.
- \(H\): maximum number of optimization decisions.

For a fixed compiler version, target, input program, and pass invocation, the IR transformation is largely deterministic. Runtime measurements are noisy and should be treated as observations with uncertainty.

## 9.1 State representation

A proposed initial state vector is:

\[
s_t = [x_t, h_t, b_t]
\]

where:

- \(x_t\): current dynamic IR features.
- \(h_t\): compact optimization-history features.
- \(b_t\): remaining optimization budget and current measurement context.

Initial IR features may include:

| Feature | Definition |
|---|---|
| Instruction count | Total instructions in defined functions |
| Basic-block count | Number of basic blocks |
| Function count | Number of defined functions |
| Loop count | Number of detected loops |
| Average loop depth | Average nesting depth |
| Maximum loop depth | Maximum detected nesting |
| Branch count | Conditional/unconditional branch counts |
| Load count | Load instructions |
| Store count | Store instructions |
| Arithmetic count | Arithmetic instruction categories |
| Comparison count | Integer/floating comparison instructions |
| PHI count | PHI instructions |
| Call count | Call instructions |
| Vector instruction count | Vector-typed instructions |
| CFG edge count | Control-flow graph edges |
| Average block size | Instructions per basic block |
| Memory ratio | Loads and stores divided by instruction count |
| Branch ratio | Branches divided by instruction count |
| IR delta | Change in selected features since previous step |
| Previous action | Encoded identifier of last pass |
| Step fraction | Current step divided by maximum steps |
| Remaining compile budget | Remaining budget fraction |

The final feature count should be documented and fixed for each experiment.

Avoid features that are unavailable or expensive to obtain. Document exact definitions, treatment of declarations, and aggregation across functions.

Normalize continuous features using statistics calculated from the training split only:

\[
\hat{x}_i=\frac{x_i-\mu_i}{\sigma_i+\epsilon}
\]

Persist the normalization parameters and apply them unchanged to validation and test programs.

The observation should include enough history and budget context to reduce state aliasing. Consider the previous action, action counts or a short action-history encoding, cumulative compilation cost, and remaining step budget.

## 9.2 Dynamic state update

After applying action \(a_t\):

\[
IR_{t+1}=\operatorname{ApplyPass}(IR_t,a_t)
\]

\[
s_{t+1}=\phi(IR_{t+1},h_{t+1},b_{t+1})
\]

where \(\phi\) is the feature extraction and state construction function.

The feature extractor must operate on the actual transformed IR, not on a predicted state.

## 9.3 Action space

Start with a restricted action space:

| ID | Action | Intended role |
|---|---|---|
| A0 | `instcombine` | Simplify and combine instructions |
| A1 | `simplifycfg` | Simplify control flow |
| A2 | `gvn` | Eliminate redundant computations |
| A3 | `licm` | Move loop-invariant computations |
| A4 | `loop-unroll` | Unroll eligible loops |
| A5 | `loop-vectorize` | Vectorize eligible loops |
| A6 | `sroa` | Scalar replacement of aggregates |
| A7 | STOP | End the episode |

This is a candidate action set, not a guarantee that every pass is valid or useful for every module.

Implementation requirements:

- Confirm pass names and availability against the pinned LLVM build.
- Respect New Pass Manager pass scopes and adaptors.
- Some actions are function, loop, or module passes; use correct nesting.
- Do not mark an action invalid merely because it makes no change.
- Record no-op transformations and their costs.
- If an action is structurally illegal for the current environment, use a documented action mask or a consistent invalid-action penalty.
- Avoid silently changing action semantics between algorithms.

Examples of possible pass invocations, to be checked against the selected LLVM version:

```bash
opt -passes=instcombine input.bc -o output.bc
opt -passes="function(gvn)" input.bc -o output.bc
opt -passes="function(loop(licm))" input.bc -o output.bc
```

Do not assume these examples cover every pass or every LLVM version.

## 9.4 Episode termination

An episode terminates when:

- The agent selects STOP.
- Maximum pass count is reached.
- Compilation budget is exhausted.
- A fatal compiler or correctness error occurs.
- A predefined resource/time limit is reached.

A no-op pass should not automatically terminate an episode unless this is an explicit experimental rule.

---

# 10. Multi-objective reward formulation

The reward must make runtime, executable size, and incremental compilation cost comparable.

Let:

- \(T_t\): measured runtime of the candidate at step \(t\).
- \(Z_t\): executable size in bytes.
- \(\Delta C_t\): incremental time for the current transformation/compilation step.
- \(T_0\): runtime of the defined reference baseline.
- \(Z_0\): size of the defined reference baseline.
- \(C_{\max}\): compilation budget for the episode.
- \(w_T,w_Z,w_C\): nonnegative objective weights.

A simple normalized reward is:

\[
R_t =
-w_T\log\left(\frac{T_t+\epsilon}{T_0+\epsilon}\right)
-w_Z\log\left(\frac{Z_t+\epsilon}{Z_0+\epsilon}\right)
-w_C\frac{\Delta C_t}{C_{\max}}
\]

subject to:

\[
w_T+w_Z+w_C=1,\quad w_i\geq0
\]

An initial configuration for sensitivity analysis may be:

\[
w_T=0.5,\quad w_Z=0.3,\quad w_C=0.2
\]

These are starting weights, not established optimal values. Evaluate alternative weight settings.

A reward based on consecutive states can emphasize incremental change:

\[
R_t =
-w_T\log\left(\frac{T_t+\epsilon}{T_{t-1}+\epsilon}\right)
-w_Z\log\left(\frac{Z_t+\epsilon}{Z_{t-1}+\epsilon}\right)
-w_C\frac{\Delta C_t}{C_{\max}}
\]

However, intermediate improvements can later be reversed. Therefore:

- Keep a terminal score based on the final candidate.
- Preserve the best valid candidate seen during the episode.
- Report the exact candidate-selection rule.
- Ensure all algorithms use the same reward and selection rule.

Important distinction: \(T_t\) is not directly available from LLVM IR. The candidate must be compiled and executed to measure runtime. This can make each environment step expensive. The first research version should measure candidates directly, while recording the cost. Surrogate models may be investigated later as a separate extension.

## 10.1 Multi-objective robustness

A weighted sum can hide trade-offs. In addition to the scalar reward, report the three raw metrics and Pareto-front results.

Run weight-sensitivity experiments, for example:

- Runtime emphasis: (0.7, 0.2, 0.1)
- Balanced: (0.5, 0.3, 0.2)
- Size emphasis: (0.3, 0.6, 0.1)
- Compilation-cost emphasis: (0.4, 0.2, 0.4)

These are illustrative configurations. Report them as separate preference settings, not as one universally optimal reward.

---

# 11. RL algorithm implementations

All agents must use the same environment, observations, action semantics, reward, episode limits, and training/test split.

## 11.1 PPO

PPO is a policy-gradient algorithm. Its policy is:

\[
\pi_\theta(a_t|s_t)
\]

The clipped objective is:

\[
L^{CLIP}(\theta)=
\mathbb{E}_t[
\min(
r_t(\theta)\hat A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t
)]
\]

where:

\[
r_t(\theta)=
\frac{\pi_\theta(a_t|s_t)}
{\pi_{\theta_{\mathrm{old}}}(a_t|s_t)}
\]

and \(\hat A_t\) is the estimated advantage.

PPO can use a stochastic policy over the discrete pass actions. Record policy entropy, value loss, policy loss, episode reward, and selected action distributions.

## 11.2 DQN

DQN estimates action values:

\[
Q(s_t,a_t;\theta)
\]

The target is:

\[
y_t=r_t+\gamma(1-d_t)\max_a Q(s_{t+1},a;\theta^-)
\]

where \(d_t\) indicates episode termination and \(\theta^-\) denotes target-network parameters.

Use:

- Experience replay.
- Target network.
- Epsilon-greedy exploration.
- A documented target update schedule.
- A documented replay-buffer policy.

## 11.3 Double DQN

Double DQN separates action selection from action evaluation:

\[
a^*=\arg\max_a Q(s_{t+1},a;\theta)
\]

\[
y_t=r_t+\gamma(1-d_t)
Q(s_{t+1},a^*;\theta^-)
\]

This is intended to reduce overestimation bias in standard DQN.

Important: standard Stable-Baselines3 DQN should not be described as Double DQN unless the implementation explicitly uses the Double DQN target. Implement the target update directly or use a verified implementation.

## 11.4 Fair comparison

Use:

- Identical training programs and held-out programs.
- Identical observation and action definitions.
- Identical reward calculation.
- Comparable policy/value network capacity.
- Multiple independent random seeds.
- Comparable environment-interaction budgets.
- Comparable hyperparameter-search budgets.
- The same hardware and measurement protocol.

PPO and replay-based DQN methods do not have identical update mechanics. Report both environment interactions and actual training computation/time rather than claiming perfect equality from a single timestep count.

---

# 12. LLVM implementation design

## 12.1 Technology stack

| Component | Technology |
|---|---|
| Compiler | LLVM/Clang 18.1.8 initial target |
| Compiler integration | LLVM New Pass Manager |
| Feature extraction | C++ LLVM pass/plugin |
| Pass execution | `opt` or in-process LLVM integration |
| RL environment | Python + Gymnasium |
| PPO | Stable-Baselines3 PPO or equivalent |
| DQN | Stable-Baselines3 DQN or custom implementation |
| Double DQN | Custom PyTorch implementation or verified implementation |
| Data processing | Python, NumPy, Pandas |
| Benchmarking | Controlled runner; Google Benchmark where appropriate |
| Correctness | LLVM verifier + differential tests |
| Experiment logging | JSONL/CSV and saved configurations |

Pin exact package versions in a lock file or environment specification. Record compiler build ID, host CPU, OS, kernel, Python version, and package versions.

## 12.2 Proposed repository structure

```text
adaptive-llvm-rl/
├── README.md
├── environment.yml
├── requirements.txt
├── configs/
│   ├── compiler.yaml
│   ├── environment.yaml
│   ├── reward.yaml
│   └── experiments.yaml
├── llvm/
│   ├── feature_extractor.cpp
│   ├── pass_executor.cpp
│   ├── correctness_checker.cpp
│   └── CMakeLists.txt
├── environment/
│   ├── llvm_env.py
│   ├── feature_processor.py
│   ├── reward_calculator.py
│   ├── benchmark_runner.py
│   └── artifact_manager.py
├── agents/
│   ├── train_ppo.py
│   ├── train_dqn.py
│   ├── train_double_dqn.py
│   ├── double_dqn.py
│   └── networks.py
├── benchmarks/
│   ├── polybench/
│   ├── cbench/
│   └── mibench/
├── experiments/
│   ├── configs/
│   ├── logs/
│   ├── checkpoints/
│   └── results/
├── evaluation/
│   ├── evaluate_baselines.py
│   ├── evaluate_agents.py
│   ├── statistical_analysis.py
│   └── generate_figures.py
└── tests/
    ├── test_feature_extractor.py
    ├── test_pass_executor.py
    ├── test_environment.py
    └── test_correctness.py
```

## 12.3 Feature extractor

The C++ LLVM feature extractor should:

1. Iterate over defined functions.
2. Count instructions and instruction categories.
3. Count basic blocks and CFG edges.
4. Analyze loops using LLVM loop analysis.
5. Calculate loop-depth statistics.
6. Count loads, stores, calls, branches, PHIs, comparisons, and vector operations.
7. Calculate ratios with safe handling for zero denominators.
8. Emit JSON with a schema version and feature names.
9. Return errors clearly and avoid corrupt/partial output.

The following is a minimal illustration, not a complete plugin:

```cpp
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"

using namespace llvm;

struct FeatureExtractor
    : PassInfoMixin<FeatureExtractor> {

    PreservedAnalyses run(
        Module &M,
        ModuleAnalysisManager &) {

        unsigned Instructions = 0;
        unsigned Branches = 0;
        unsigned Loads = 0;
        unsigned Stores = 0;
        unsigned Blocks = 0;
        unsigned Functions = 0;

        for (Function &F : M) {
            if (F.isDeclaration())
                continue;

            Functions++;

            for (BasicBlock &BB : F) {
                Blocks++;

                for (Instruction &I : BB) {
                    Instructions++;

                    if (isa<BranchInst>(I))
                        Branches++;

                    if (isa<LoadInst>(I))
                        Loads++;

                    if (isa<StoreInst>(I))
                        Stores++;
                }
            }
        }

        errs() << "Instructions: " << Instructions << "\n";
        errs() << "Branches: " << Branches << "\n";
        errs() << "Loads: " << Loads << "\n";
        errs() << "Stores: " << Stores << "\n";
        errs() << "Blocks: " << Blocks << "\n";
        errs() << "Functions: " << Functions << "\n";

        return PreservedAnalyses::all();
    }
};
```

The coding agent must complete plugin registration, `llvmGetPassPluginInfo`, CMake integration, JSON serialization, loop/CFG features, and tests. Do not leave the final feature extractor as console-only output.

## 12.4 Pass executor

The executor should accept:

- Input bitcode path.
- Action identifier.
- Compiler/pass configuration.
- Output artifact path.
- Timeout and resource limits.

It should return a structured record with success, pass name, elapsed time, output path, verifier result, and error information.

The executor must use the appropriate New Pass Manager nesting for each pass. It must not assume all pass names are valid at module scope.

---

# 13. Python Gymnasium environment

The environment should implement:

```python
reset(seed=None, options=None)
step(action)
```

Observation:

- A fixed-length normalized numerical feature vector.
- Dynamic features recalculated after every pass.
- History and budget features.

Action:

- Discrete pass identifier plus STOP.
- Optional action mask only for actions that are genuinely invalid under the defined action semantics.

Termination:

- STOP selected.
- Maximum action count reached.
- Compilation budget reached.
- Fatal failure or correctness violation.

Truncation and termination must be distinguished correctly in Gymnasium.

## 13.1 Environment pseudocode

```python
class LLVMOptimizationEnv(gym.Env):

    def reset(self, seed=None, options=None):
        restore_original_bitcode()
        reset_episode_history()
        measure_or_load_reference_metrics()
        state = extract_dynamic_features()
        return normalize(state), info

    def step(self, action):
        if action == STOP:
            finalize_episode()
            return observation, terminal_reward, True, False, info

        previous_metrics = current_metrics()

        result = execute_one_llvm_pass(action)

        if not result.success:
            handle_failure_consistently()
            return next_observation, penalty, terminated, truncated, info

        verify_ir()
        compile_candidate()
        run_correctness_tests()

        if correctness_failure:
            reject_candidate_and_record_failure()

        measure_runtime_size_and_compile_cost()
        next_state = extract_dynamic_features()
        reward = calculate_reward(previous_metrics, current_metrics())

        update_best_valid_candidate()
        return next_state, reward, terminated, truncated, info
```

This is pseudocode. The implementation must define rollback behavior, failed-action semantics, timeout behavior, terminal scoring, and best-candidate selection explicitly.

## 13.2 Measurement design

Avoid measuring only once. Runtime can vary due to CPU frequency, scheduling, cache effects, thermal conditions, and background processes.

Use:

- Warm-up runs.
- Repeated timed runs.
- Median or another predeclared robust estimator.
- Fixed input data.
- Controlled CPU affinity where practical.
- Consistent machine conditions.
- Recorded machine metadata.

Do not use noisy single-run measurements as if they were exact ground truth.

## 13.3 Compilation-time accounting

Keep separate fields for:

- LLVM pass execution time.
- Candidate compilation time.
- Policy inference time.
- Benchmark execution time.
- RL training time.
- Total search/tuning time.

The paper's primary compilation-cost objective must be defined unambiguously. A recommended definition is incremental optimization and compilation wall-clock time required to produce the candidate, excluding benchmark runtime and offline RL training. Also report total tuning cost separately.

---

# 14. Baselines and benchmarks

## 14.1 Compiler baselines

Evaluate at least:

- LLVM `-O0`
- LLVM `-O2`
- LLVM `-O3`
- LLVM `-Oz` (useful code-size-oriented baseline)
- Random pass selection under a fixed budget
- Greedy or simple heuristic selection
- PPO
- DQN
- Double DQN

Add fixed-budget random search over pass sequences if feasible. This helps test whether RL offers an advantage over a simpler search method.

All baselines must use the same LLVM build, target, link settings, input data, and measurement conditions wherever applicable.

## 14.2 Benchmark suites

Start small and expand only after the environment is stable.

### PolyBench/C
Useful for loop-heavy and numerical kernels.

Repository:
https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1

### cBench
Useful for a broader collection of C programs.

Information:
https://ctuning.org/wiki/index.php/CTools:CBench

### MiBench
Useful for embedded and resource-constrained workloads.

Repository:
https://github.com/embecosm/mibench

SPEC CPU may be considered if legitimate access and licensing are available.

Record benchmark version, selected programs, input sizes, build instructions, and exclusions.

---

# 15. Dataset split and generalization

Split by program identity, not by repeated measurements or episodes from the same program.

An initial split can be:

- 60% training programs.
- 20% validation programs.
- 20% test programs.

The actual split should be stratified by program type and size where possible. Publish the exact program lists and split-generation seed.

Rules:

- Training programs may be used for learning.
- Validation programs may be used for hyperparameter selection and model selection.
- Test programs must remain unseen until final evaluation.
- Do not tune reward weights or policies on the test set.
- Do not allow repeated builds of the same source program to leak across splits.

A stronger generalization experiment is cross-benchmark evaluation, such as training on selected PolyBench/C programs and testing on cBench programs. Report this separately because benchmark distributions may differ.

---

# 16. Experimental protocol

## 16.1 Primary comparison

Compare:

- PPO
- DQN
- Double DQN
- LLVM `-O2`
- LLVM `-O3`
- LLVM `-Oz`
- Random selection
- Fixed-budget random search or a documented heuristic

Use at least five independent RL training seeds as an initial target. More seeds may be needed if variance is high or compute permits.

## 16.2 Primary metrics

| Metric | Definition |
|---|---|
| Runtime | Median or predeclared robust statistic over repeated runs |
| Binary size | Executable file size in bytes |
| Compilation time | Incremental compiler optimization/build time |
| Speedup | Baseline runtime divided by candidate runtime |
| Size reduction | Relative binary-size reduction |
| Compile overhead | Relative compilation-time increase |
| Correctness | Differential test pass rate and failure count |
| Search cost | Number of candidate evaluations and total tuning time |
| Generalization | Performance on held-out programs |

Formulas:

\[
Speedup=\frac{T_{baseline}}{T_{candidate}}
\]

\[
SizeReduction(\%)=
\frac{Z_{baseline}-Z_{candidate}}{Z_{baseline}}\times100
\]

\[
CompileOverhead(\%)=
\frac{C_{candidate}-C_{baseline}}{C_{baseline}}\times100
\]

Use consistent baseline definitions in every table. Report raw per-program metrics as well as aggregate ratios. Geometric means are appropriate for many ratio metrics, but should be accompanied by distributions and per-program results.

## 16.3 Statistical analysis

- Use paired comparisons where each method is evaluated on the same programs.
- Report confidence intervals.
- Report effect sizes.
- Consider Wilcoxon signed-rank tests for paired non-normal data.
- Use paired t-tests only when assumptions are reasonable.
- Use bootstrap confidence intervals for aggregate ratios if suitable.
- Correct for multiple comparisons when conducting many statistical tests.
- Report both statistical and practical significance.

## 16.4 Ablation studies

| Experiment | Question |
|---|---|
| Static vs dynamic features | Does re-extracting IR features after every pass help? |
| Single vs multi-objective reward | What is the cost of optimizing multiple objectives? |
| With vs without compile penalty | Does compilation-cost awareness change policy behavior? |
| Different action sets | How sensitive is performance to available passes? |
| With vs without history features | Does pass history reduce state aliasing? |
| With vs without action masking | Does masking improve stability or constrain useful exploration? |
| In-domain vs cross-benchmark | Does the policy generalize? |
| Different episode budgets | How does search budget affect results? |
| Different reward weights | How do objective preferences change the Pareto trade-off? |

---

# 17. Correctness and reliability requirements

Correctness is a hard requirement, not merely another performance metric.

For every candidate:

1. Verify the LLVM IR.
2. Compile the candidate.
3. Run a fixed deterministic correctness corpus.
4. Compare output and exit status against a reference executable.
5. Record crashes, timeouts, verifier failures, and output mismatches.
6. Reject invalid candidates from the set of deployable outputs.
7. Retain a record of failed candidates for analysis.

Do not claim formal equivalence unless a formal equivalence-checking method is actually implemented and validated.

A failed pass or invalid candidate must not silently corrupt the next episode. Use isolated artifacts and reliable rollback.

---

# 18. Threats to validity

Discuss these explicitly in the paper:

- **Benchmark representativeness:** Results on a small benchmark suite may not generalize to all software.
- **Measurement noise:** Runtime varies with system conditions.
- **Compiler version dependence:** Pass behavior and pipelines can change between LLVM releases.
- **Target dependence:** Results on one CPU may not transfer to another.
- **Reward sensitivity:** Chosen weights influence the learned policy.
- **Training cost:** Offline RL training may be expensive.
- **State abstraction:** A limited feature vector may omit important program properties.
- **Action-set limitation:** The chosen passes do not represent all LLVM optimizations.
- **Correctness testing limitations:** Differential testing does not prove equivalence for all inputs.
- **Baseline fairness:** Different compiler flags or build settings can invalidate comparisons.
- **Selection bias:** Choosing only programs where the method performs well can inflate reported gains.

---

# 19. Coding roadmap

The implementation should proceed in stages. Do not begin by training all three RL agents.

## Stage 1 — Environment setup
- Install LLVM/Clang and development headers.
- Confirm `clang`, `opt`, `llvm-dis`, and `llvm-config`.
- Compile a small C program.
- Generate and inspect bitcode.
- Record exact versions.

Deliverable: reproducible compiler installation and a working sample.

## Stage 2 — Feature extractor
- Implement C++ LLVM pass/plugin.
- Count instructions, blocks, functions, branches, loads, stores, and PHIs.
- Add loop and CFG analysis.
- Export structured JSON.
- Add unit tests.

Deliverable: reliable feature JSON for a set of sample programs.

## Stage 3 — Pass executor
- Implement one-pass-at-a-time execution.
- Support the initial action set.
- Handle pass scopes/adaptors.
- Save input and output bitcode separately.
- Run verifier.
- Log pass timing and errors.

Deliverable: deterministic pass execution tool.

## Stage 4 — Benchmark runner
- Compile candidates.
- Run correctness tests.
- Measure runtime repeatedly.
- Measure executable size.
- Measure incremental compilation cost.
- Record environment metadata.

Deliverable: a reliable measurement record for every candidate.

## Stage 5 — Gymnasium environment
- Implement `reset()` and `step()`.
- Implement observations and normalization.
- Implement action semantics and STOP.
- Implement reward calculation.
- Add episode budgets and rollback.
- Add best-valid-candidate tracking.
- Test with random actions.

Deliverable: an environment that passes Gymnasium checks and integration tests.

## Stage 6 — PPO
- Implement PPO training.
- Save checkpoints.
- Log reward and action distribution.
- Test deterministic inference.
- Evaluate on validation programs.

Deliverable: first trained policy.

## Stage 7 — DQN and Double DQN
- Implement DQN with replay buffer and target network.
- Implement Double DQN target calculation explicitly.
- Verify the target calculation with unit tests.
- Use comparable model sizes and training budgets.

Deliverable: three trained agents.

## Stage 8 — Main experiments
- Run LLVM baselines.
- Run each RL agent across multiple seeds.
- Evaluate held-out programs.
- Save raw metrics and action sequences.

Deliverable: complete experiment dataset.

## Stage 9 — Ablations and statistics
- Run feature and reward ablations.
- Run cross-benchmark tests.
- Calculate confidence intervals and effect sizes.
- Generate figures and tables from raw logs.

Deliverable: reproducible analysis outputs.

## Stage 10 — Manuscript
- Write introduction and motivation.
- Complete related-work review.
- Explain MDP and algorithm design.
- Document LLVM implementation.
- Present experimental protocol.
- Report results, limitations, and threats to validity.
- Release code and configurations where permitted.

A first working prototype may be achievable in roughly 8–12 weeks of regular development, but a complete and statistically robust evaluation may take longer.

---

# 20. Expected paper structure

1. Introduction
2. Background and Related Work
3. Research Gap and Problem Formulation
4. Proposed AMO-LLVM Architecture
5. Dynamic IR State Representation
6. Multi-Objective Reward Design
7. PPO, DQN, and Double DQN Implementations
8. Experimental Setup
9. Results and Discussion
10. Ablation and Generalization Studies
11. Threats to Validity
12. Conclusion and Future Work

---

# 21. Related work to verify and review

The research agent must conduct an up-to-date literature review before finalizing novelty claims. Relevant starting points include:

- MLGO: machine-learning-guided compiler optimization and LLVM integration.
- POSET-RL: reinforcement-learning-based compiler phase ordering.
- CompilerGym: compiler optimization environments and LLVM phase-ordering research.
- Work on off-policy deep reinforcement learning for LLVM phase ordering.
- Compiler autotuning and generalization work such as GRACE.
- Recent LLM/RL compiler optimization work such as Compiler-R1.
- Recent studies on missed compiler optimizations and benchmark design.

Useful starting resources:

- LLVM New Pass Manager documentation: https://llvm.org/docs/NewPassManager.html
- LLVM opt command guide: https://llvm.org/docs/CommandGuide/opt.html
- CompilerGym: https://github.com/facebookresearch/CompilerGym
- PolyBench/C: https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1
- cBench information: https://ctuning.org/wiki/index.php/CTools:CBench
- MiBench: https://github.com/embecosm/mibench

For each related paper, record:
- Exact title and authors.
- Publication venue and year.
- DOI or stable URL.
- Compiler and version.
- RL algorithm.
- State representation.
- Action space.
- Reward/objectives.
- Benchmarks.
- Evaluation metrics.
- Limitations identified by the authors.
- How the proposed project differs.

Do not cite a paper based only on a search-result snippet. Verify the actual publication and claims.

---

# 22. Novelty positioning

A simple claim such as “we use RL to select LLVM passes” is insufficient because compiler phase ordering and ML-guided optimization are established research topics.

Likewise, dynamic IR features, multi-objective optimization, and PPO/DQN comparisons may each have precedents.

The proposed contribution to investigate is:

> A reproducible LLVM optimization framework that compares policy-gradient and value-based reinforcement-learning methods under a common dynamic IR state representation and a measured multi-objective reward incorporating execution time, executable size, and incremental compilation cost, with explicit evaluation of correctness, search cost, and cross-program generalization.

This is a research hypothesis and positioning statement, not a verified novelty claim. The agent must identify the closest prior work and revise the claim accordingly.

A strong paper must demonstrate at least one meaningful advantage, such as:
- Better trade-offs on held-out programs.
- Lower search cost for comparable quality.
- More stable policy behavior.
- Better generalization.
- A clearer understanding of when each RL algorithm works or fails.

If no meaningful advantage is observed, report the result honestly and consider reframing the contribution as a systematic comparative study.

---

# 23. Instructions to the coding/research agent

Work incrementally. Do not generate the entire system in one untested step.

## Required operating rules

1. Begin by inspecting the development environment and confirming the installed compiler/tool versions.
2. Pin the LLVM version and Python dependencies.
3. Create the repository structure and a concise README.
4. Implement and test the feature extractor before RL.
5. Implement and test pass execution before RL.
6. Implement correctness and measurement infrastructure before RL.
7. Validate the Gymnasium environment with random actions before training.
8. Implement PPO first, then DQN, then Double DQN.
9. Write unit and integration tests for each module.
10. Use configuration files instead of hard-coded experiment settings.
11. Preserve all raw experiment data.
12. Never fabricate benchmark results or publication claims.
13. Never modify the test split based on observed test performance.
14. Document every deviation from this proposal.
15. If a technical decision is uncertain, inspect the installed LLVM documentation and test a minimal example before implementing it broadly.
16. Prefer a small working vertical slice over a large untested codebase.
17. Report blockers explicitly rather than silently substituting a different method.

## First task sequence

The first coding session should do only the following:

1. Inspect Ubuntu version, CPU, RAM, disk space, and available compiler tools.
2. Install or verify the pinned LLVM/Clang toolchain.
3. Compile a tiny C program.
4. Generate LLVM bitcode.
5. Apply one pass using `opt`.
6. Verify the output bitcode.
7. Record exact commands and results in `docs/environment_setup.md`.

Do not start PPO, DQN, or Double DQN until this sequence works.

## Required agent progress report

At the end of each implementation stage, report:

- What was implemented.
- Files created or changed.
- Exact commands to reproduce.
- Tests executed and their outcomes.
- Known limitations.
- Next stage.
- Any deviations from this proposal.

---

# 24. Definition of done

The project is ready for a serious experimental paper only when:

- [ ] LLVM setup is pinned and reproducible.
- [ ] Dynamic IR features are extracted after each pass.
- [ ] The action set is implemented with correct pass scopes.
- [ ] Every candidate is verified and correctness-tested.
- [ ] Runtime, binary size, and compilation cost are measured consistently.
- [ ] PPO, DQN, and Double DQN are implemented correctly.
- [ ] The agents use a common environment and reward definition.
- [ ] Baselines include `-O2`, `-O3`, and a code-size-oriented baseline.
- [ ] Training, validation, and test programs are separated by program identity.
- [ ] Multiple random seeds are evaluated.
- [ ] Generalization and ablation experiments are complete.
- [ ] Statistical analysis is reproducible.
- [ ] Raw results, configurations, and scripts are preserved.
- [ ] Novelty claims are checked against the closest prior work.
- [ ] Limitations and negative results are reported honestly.

---

# 25. Final guiding principle

The project should be treated as a **compiler-systems research project first and an RL project second**.

The most important asset is not the neural network. It is a trustworthy experimental environment that applies real LLVM transformations, measures their effects correctly, preserves program behavior, and provides comparable observations and rewards to all three RL algorithms.

Build that foundation first. Then the PPO, DQN, and Double DQN comparison will be meaningful, reproducible, and potentially publishable.

---

# Implementation status and deviations (2026-12-10)

- Stages 1–10 have executable code, actual saved experiments, tests, generated
  analysis, and documentation. The detailed outcome is in
  `docs/experimental_results.md`.
- LLVM 18.1.3 was pinned instead of 18.1.8 because it was the compatible
  available Ubuntu package.
- The implementation uses explicit pure-Python neural networks rather than
  a third-party framework because external wheel installation was not
  authorized. The Double DQN target is implemented and unit-tested directly.
- PolyBench/C and MiBench were integrated at pinned commits. Stable cBench
  retrieval was unavailable and is a documented limitation.
- The completed committed-revision study used three train, one validation, two test, and two
  external programs, five RL seeds, 12 episodes per training run, and
  three timed evaluation samples. This is a pilot-scale, CPU-limited study.
- All 170 main and 24 ablation summary records passed verifier and differential
  correctness checks. The raw log retains 1,895 pass attempts, including five
  safely rejected failures, and all 200 random-search trials. The learned
  methods did not outperform LLVM `-O2`; statistical comparisons were
  inconclusive. No novelty or superiority claim is made.
