# System Architecture

AMO-LLVM separates compiler operations, measurement, the MDP, agents, and
analysis. No RL code directly embeds LLVM pass semantics.

```text
C source + manifest
       |
       v
BenchmarkRunner -- reference -O0 build --> differential output
       |
       +--> initial .bc
                 |
                 v
LLVMOptimizationEnv <-- AmoFeatures.so
       |    ^              |
       |    |              +-- 23 dynamic IR features
       |    +-- normalize 71-value state (history/search/pass outcomes/remarks)
       v
PPO / DQN / Double DQN / Random Forest / Contextual Bandit
       |
       +-- pass action
              |
              v
PassExecutor: opt action + verify
              |
              v
candidate compile -> verifier/output correctness -> 12 timed samples
              |
              +-- valid: update IR, reward, best candidate
              +-- invalid: rollback, penalty, failure record
              |
              v
       raw JSONL + checkpoints
              |
              v
statistics + CSV + SVG (no manual result data)
```

## Component responsibilities

### C++ LLVM layer

- `llvm/feature_extractor.cpp` is an LLVM New Pass Manager module pass named
  `amo-features`.
- It inspects only defined functions, requests LLVM loop analysis, and emits
  atomic structured JSON at the caller-selected path.
- `llvm/CMakeLists.txt` checks for the exact LLVM package version.

### Python compiler layer

- `environment/config.py` validates YAML and resolves pinned LLVM binaries.
- `environment/pass_executor.py` maps an action to one pass pipeline. Input and
  output bitcode paths must differ. Each output is verified independently.
- `environment/feature_extractor.py` runs the plugin under a subprocess
  timeout and validates schema version and all expected features.

### Benchmark layer

- `environment/benchmark_catalog.py` models single- and multi-source
  benchmarks, include directories, definitions, libraries, inputs, and split.
- `environment/benchmark_runner.py` compiles reference and candidates, compares
  exit status/output, records verifier state, runs warmups, captures repeated
  wall-clock samples, and uses the median.
- `benchmarks/suite_versions.json` pins PolyBench and MiBench source commits.
  cBench is explicitly blocked rather than silently substituted.

### MDP and reliability

`environment/llvm_env.py` implements `reset` and Gymnasium's five-value `step`
contract. Each episode starts from a fresh input bitcode and artifact
directory. Failed passes and incorrect candidates never replace the current
bitcode. The environment distinguishes termination (`STOP`) from truncation
(action or compilation budget).

The best valid candidate is tracked by the same scalar multi-objective quality
score used across methods. A later harmful pass cannot destroy the saved best
artifact.

### Agents

`agents/networks.py` is a one-hidden-layer network with explicit tanh
backpropagation and Adam. DQN has replay and a target network. Double DQN
overrides only the target calculation: the online network chooses the next
action and the target network evaluates it. PPO uses clipped policy loss, GAE,
value loss, entropy, and action sampling from softmax.

### Experiment and reporting layer

Training, baseline, agent-evaluation, and ablation runners append JSONL raw
records. The manifest hashes all five core configs. `evaluation` reads only
those saved records to produce CSV summaries, exact Wilcoxon signed-rank tests,
Holm correction, bootstrap intervals, and SVG figures.

## Isolation invariants

1. Every episode uses immutable source bitcode copies.
2. Every transformed module is verifier-checked.
3. Candidate behavior is compared with one persisted, repeated-median `-O0` reference per program shared by every method.
4. A failed action is rolled back to the last accepted bitcode.
5. The test split is selected by source/program identity in the manifest; variants of a source cannot appear in multiple splits.
6. Normalization, reward weights, and checkpoints are selected from training and validation data only.
7. Compiler search cost is separated from final candidate generation cost and is constrained by aggregate budget.
8. Raw transition state vectors are retained for random-forest and contextual-bandit training.
9. No analysis script writes or changes a raw experiment record.
