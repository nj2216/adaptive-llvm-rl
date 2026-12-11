# Environment Setup

## Recorded development host

| Item | Value |
|---|---|
| OS | Ubuntu 24.04.5 LTS |
| Kernel | Linux 6.12.115-adc.6 x86-64 |
| CPU | AMD EPYC 9V74, 2 vCPUs exposed |
| Memory | 7.5 GiB, no swap |
| Available disk at setup | 9.7 GiB |
| Python | 3.12.3 |
| Clang/LLVM/opt | 18.1.3 (Ubuntu build) |
| CMake | 3.28.3 |
| Ninja | 1.11.1 |
| PyYAML | 6.0.1 |

The plan's desired 18.1.8 package was not available in Ubuntu 24.04. The
available 18.1.3 packages were selected and pinned consistently; CMake refuses
any other LLVM package version. System GPU acceleration was not assumed.

## LLVM installation

```bash
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  clang-18=1:18.1.3-1ubuntu1 \
  llvm-18=1:18.1.3-1ubuntu1 \
  llvm-18-dev=1:18.1.3-1ubuntu1 \
  cmake=3.28.3-1build7 \
  ninja-build=1.11.1-2
```

Some package sources unrelated to Ubuntu returned DNS warnings during setup;
Ubuntu archives completed the LLVM installation. A later request for
system-wide Python package installation was not authorized by the execution
environment. The implementation therefore has no large numerical or ML runtime
dependency: networks, replay, PPO updates, statistics, and SVG plotting use the
Python standard library, while the system-provided PyYAML 6.0.1 reads config.

## Build the LLVM plugin

After creating the environment from `environment.yml`, activate it and build
against its LLVM 18.1.3 development package. The system compiler is used for
compatibility with the conda LLVM headers:

```bash
conda activate adaptive-llvm-rl
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=/usr/bin/cc \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DLLVM_DIR="$CONDA_PREFIX/lib/cmake/llvm"
cmake --build build --parallel 2
```

The resulting plugin is `build/llvm/AmoFeatures.so`.

## Stage-1 toolchain smoke test

The following operations were executed successfully against a deterministic C
program:

```bash
clang-18 -O0 test.c -o test
clang-18 -O0 -Xclang -disable-O0-optnone \
  -emit-llvm -c test.c -o test.bc
opt-18 -passes=instcombine -verify-each test.bc -o test.opt.bc
llvm-dis-18 test.opt.bc -o test.ll
opt-18 -passes=verify test.opt.bc -disable-output
clang-18 test.opt.bc -o test.opt
./test && ./test.opt
```

The original and transformed executables both produced the expected output.
The sample bitcode was 2.7 KiB before and after this pass, the disassembly was
valid, and the verifier succeeded.

## Full feature-extractor check

```bash
clang-18 -O0 -Xclang -disable-O0-optnone \
  -emit-llvm -c tests/fixtures/feature_sample.c -o sample.bc
opt-18 -load-pass-plugin=build/llvm/AmoFeatures.so \
  -passes=amo-features \
  -amo-features-output=features.json \
  sample.bc -disable-output
```

The fixture reports two defined functions, one loop, control-flow edges, and a
30-to-26 instruction reduction after `instcombine`.

## Python environment

Use the repository root on the import path. No package installation is
required for the implemented algorithms beyond PyYAML:

```bash
python3 -m unittest discover -v
```

`requirements.txt` and `environment.yml` pin `PyYAML==6.0.1` for fresh
environments. The `gymnasium` package is optional: when installed, the
environment uses native `gymnasium.Env`, `Discrete`, and `Box`; otherwise the
repository provides an API-compatible fallback implementing the same
`reset`/`step`, spaces, and observation/action contracts. This fallback is a
portability compromise and is recorded in the limitations.

## Pin verification

```bash
clang-18 --version | head -n 2
llvm-config-18 --version
opt-18 --version | head -n 4
cmake --version | head -n 1
python3 --version
```

The experiment manifest repeats these values with configuration SHA-256
hashes, platform identity, Python version, and Git revision.
