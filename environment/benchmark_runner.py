from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .artifact_manager import ArtifactManager
from .benchmark_catalog import BenchmarkSpec
from .config import CompilerConfig


@dataclass(frozen=True)
class RunOutcome:
    return_code: int
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool = False


@dataclass(frozen=True)
class CandidateMetrics:
    program_id: str
    executable_path: str
    runtime_seconds: float
    runtime_samples: tuple[float, ...]
    executable_size_bytes: int
    compilation_seconds: float
    optimization_seconds: float
    correctness: bool
    verifier_success: bool
    exit_code: int
    expected_exit_code: int
    output_matches: bool
    stderr: str
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["runtime_samples"] = list(self.runtime_samples)
        return value


class BenchmarkRunner:
    def __init__(
        self,
        compiler: CompilerConfig,
        *,
        output_root: str | Path,
        warmup_runs: int = 1,
        timed_runs: int = 3,
        timeout_seconds: float = 10.0,
        pin_cpu: int | str | None = None,
    ) -> None:
        if warmup_runs < 0 or timed_runs < 1:
            raise ValueError("warmup_runs must be nonnegative and timed_runs positive")
        self.compiler = compiler
        self.output_root = ArtifactManager.create(output_root).root
        self.clang = compiler.llvm_path("clang")
        self.opt = compiler.llvm_path("opt")
        self.llvm_link = compiler.llvm_path("llvm-link")
        self.warmup_runs = warmup_runs
        self.timed_runs = timed_runs
        self.timeout_seconds = timeout_seconds
        self.pin_cpu = self._resolve_cpu(pin_cpu)

    @staticmethod
    def _resolve_cpu(pin_cpu: int | str | None) -> int | None:
        if pin_cpu is None:
            return None
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            return None
        available = sorted(os.sched_getaffinity(0))
        selected = min(available) if pin_cpu == "auto" else int(pin_cpu)
        if selected not in available:
            raise ValueError(
                f"pin_cpu={selected} is outside the available CPU affinity {available}"
            )
        return selected

    def compile_source_to_bitcode(
        self, spec: BenchmarkSpec, output_path: str | Path
    ) -> tuple[Path, float, str]:
        if not spec.source.is_file():
            raise FileNotFoundError(f"Benchmark source is missing: {spec.source}")
        output = Path(output_path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        flags = [
            str(value) for value in self.compiler.llvm.get("compile_flags", [])
        ]
        flags.extend(f"-I{directory}" for directory in spec.include_dirs)
        flags.extend(f"-D{define}" for define in spec.defines)
        started = time.perf_counter()
        stderr: list[str] = []
        bitcodes: list[Path] = []
        for index, source in enumerate(spec.sources):
            source_bitcode = (
                output if len(spec.sources) == 1 else output.parent / f"{output.stem}-{index}.bc"
            )
            process = subprocess.run(
                [
                    str(self.clang),
                    *flags,
                    "-emit-llvm",
                    "-c",
                    str(source),
                    "-o",
                    str(source_bitcode),
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            stderr.append(process.stderr)
            if process.returncode != 0:
                raise RuntimeError(
                    f"source compilation failed for {spec.program_id}: "
                    f"{process.stderr.strip()}"
                )
            bitcodes.append(source_bitcode)
        if len(bitcodes) > 1:
            process = subprocess.run(
                [str(self.llvm_link), *(str(path) for path in bitcodes), "-o", str(output)],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            stderr.append(process.stderr)
            if process.returncode != 0:
                raise RuntimeError(
                    f"bitcode linking failed for {spec.program_id}: {process.stderr.strip()}"
                )
        elapsed = time.perf_counter() - started
        return output, elapsed, "".join(stderr)

    def _run_executable(
        self, executable: Path, spec: BenchmarkSpec
    ) -> RunOutcome:
        started = time.perf_counter()
        try:
            process = subprocess.run(
                [str(executable), *spec.arguments],
                input=spec.stdin,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
                env={**os.environ, "LC_ALL": "C"},
                preexec_fn=(
                    (lambda: os.sched_setaffinity(0, {self.pin_cpu}))
                    if self.pin_cpu is not None
                    else None
                ),
            )
            return RunOutcome(
                return_code=process.returncode,
                stdout=process.stdout,
                stderr=process.stderr,
                elapsed_seconds=time.perf_counter() - started,
            )
        except subprocess.TimeoutExpired as exc:
            return RunOutcome(
                return_code=-1,
                stdout=(exc.stdout or b"").decode(errors="replace"),
                stderr=(exc.stderr or b"").decode(errors="replace"),
                elapsed_seconds=time.perf_counter() - started,
                timed_out=True,
            )

    def _compile_reference(
        self, spec: BenchmarkSpec, run_directory: Path
    ) -> tuple[Path, RunOutcome, float]:
        executable = run_directory / "reference"
        flags = [str(value) for value in self.compiler.llvm.get("link_flags", [])]
        flags.extend(f"-I{directory}" for directory in spec.include_dirs)
        flags.extend(f"-D{define}" for define in spec.defines)
        started = time.perf_counter()
        process = subprocess.run(
            [
                str(self.clang),
                "-O0",
                *(str(source) for source in spec.sources),
                *flags,
                *(str(library) for library in spec.libraries),
                "-o",
                str(executable),
            ],
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        elapsed = time.perf_counter() - started
        if process.returncode != 0:
            raise RuntimeError(
                f"reference compilation failed for {spec.program_id}: {process.stderr.strip()}"
            )
        outcome = self._run_executable(executable, spec)
        if outcome.timed_out:
            raise RuntimeError(f"reference execution timed out for {spec.program_id}")
        return executable, outcome, elapsed

    def evaluate_reference(
        self, spec: BenchmarkSpec, *, label: str = "reference"
    ) -> CandidateMetrics:
        run_directory = self.output_root / spec.program_id / label
        run_directory.mkdir(parents=True, exist_ok=True)
        executable, expected, compilation_seconds = self._compile_reference(
            spec, run_directory
        )
        for _ in range(self.warmup_runs):
            self._run_executable(executable, spec)
        outcomes = [
            self._run_executable(executable, spec) for _ in range(self.timed_runs)
        ]
        samples = tuple(outcome.elapsed_seconds for outcome in outcomes)
        correct = bool(outcomes) and all(
            not outcome.timed_out
            and outcome.return_code == expected.return_code
            and outcome.stdout == expected.stdout
            and outcome.stderr == expected.stderr
            for outcome in outcomes
        )
        return CandidateMetrics(
            program_id=spec.program_id,
            executable_path=str(executable),
            runtime_seconds=statistics.median(samples) if samples else float("inf"),
            runtime_samples=samples,
            executable_size_bytes=executable.stat().st_size,
            compilation_seconds=compilation_seconds,
            optimization_seconds=0.0,
            correctness=correct,
            verifier_success=True,
            exit_code=expected.return_code,
            expected_exit_code=expected.return_code,
            output_matches=correct,
            stderr=expected.stderr,
            metadata={
                "method": "llvm-O0",
                "level": "O0",
                "reference_label": label,
                "reference_measurement": "shared-per-program",
                "expected_stdout": expected.stdout,
                "expected_stderr": expected.stderr,
                "warmup_runs": self.warmup_runs,
                "timed_runs": self.timed_runs,
                "runtime_statistic": "median",
                "pinned_cpu": self.pin_cpu,
                "source_sha256": hashlib.sha256(spec.source.read_bytes()).hexdigest(),
            },
        )

    def evaluate_bitcode(
        self,
        spec: BenchmarkSpec,
        bitcode_path: str | Path,
        *,
        label: str,
        optimization_seconds: float = 0.0,
        reference: RunOutcome | CandidateMetrics | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CandidateMetrics:
        source_bitcode = Path(bitcode_path).resolve()
        run_directory = self.output_root / spec.program_id / label
        run_directory.mkdir(parents=True, exist_ok=True)
        if not source_bitcode.is_file():
            raise FileNotFoundError(f"Candidate bitcode is missing: {source_bitcode}")

        if reference is None:
            _, reference, _ = self._compile_reference(spec, run_directory)
        if isinstance(reference, CandidateMetrics):
            if (
                "expected_stdout" not in reference.metadata
                or "expected_stderr" not in reference.metadata
            ):
                raise ValueError(
                    "CandidateMetrics references must contain differential outputs"
                )
            expected_outcome = RunOutcome(
                return_code=reference.exit_code,
                stdout=str(reference.metadata["expected_stdout"]),
                stderr=str(reference.metadata["expected_stderr"]),
                elapsed_seconds=reference.runtime_seconds,
            )
        else:
            expected_outcome = reference

        verifier = subprocess.run(
            [str(self.opt), "-passes=verify", str(source_bitcode), "-disable-output"],
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        verifier_success = verifier.returncode == 0
        executable = run_directory / "candidate"
        compilation_started = time.perf_counter()
        compile_process = subprocess.run(
            [
                str(self.clang),
                str(source_bitcode),
                *(str(library) for library in spec.libraries),
                "-o",
                str(executable),
            ],
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        compilation_seconds = time.perf_counter() - compilation_started
        if not verifier_success or compile_process.returncode != 0:
            return CandidateMetrics(
                program_id=spec.program_id,
                executable_path=str(executable),
                runtime_seconds=float("inf"),
                runtime_samples=(),
                executable_size_bytes=0,
                compilation_seconds=compilation_seconds,
                optimization_seconds=optimization_seconds,
                correctness=False,
                verifier_success=verifier_success,
                exit_code=compile_process.returncode,
                expected_exit_code=expected_outcome.return_code,
                output_matches=False,
                stderr=compile_process.stderr or verifier.stderr,
                metadata=metadata or {},
            )

        for _ in range(self.warmup_runs):
            warmup = self._run_executable(executable, spec)
            if warmup.timed_out:
                break
        outcomes = [
            self._run_executable(executable, spec) for _ in range(self.timed_runs)
        ]
        measured = [outcome for outcome in outcomes if not outcome.timed_out]
        first = measured[0] if measured else RunOutcome(-1, "", "timeout", 0.0, True)
        output_matches = all(
            outcome.return_code == expected_outcome.return_code
            and outcome.stdout == expected_outcome.stdout
            and outcome.stderr == expected_outcome.stderr
            for outcome in outcomes
            if not outcome.timed_out
        )
        output_matches = bool(measured) and output_matches and len(measured) == len(outcomes)
        correctness = (
            verifier_success
            and compile_process.returncode == 0
            and output_matches
            and len(measured) == self.timed_runs
        )
        samples = tuple(outcome.elapsed_seconds for outcome in measured)
        bitcode_hash = hashlib.sha256(source_bitcode.read_bytes()).hexdigest()
        return CandidateMetrics(
            program_id=spec.program_id,
            executable_path=str(executable),
            runtime_seconds=statistics.median(samples) if samples else float("inf"),
            runtime_samples=samples,
            executable_size_bytes=executable.stat().st_size if executable.exists() else 0,
            compilation_seconds=compilation_seconds,
            optimization_seconds=optimization_seconds,
            correctness=correctness,
            verifier_success=verifier_success,
            exit_code=first.return_code,
            expected_exit_code=expected_outcome.return_code,
            output_matches=output_matches,
            stderr=first.stderr,
            metadata={
                **(metadata or {}),
                "bitcode_sha256": bitcode_hash,
                "source_sha256": hashlib.sha256(spec.source.read_bytes()).hexdigest(),
                "warmup_runs": self.warmup_runs,
                "timed_runs": self.timed_runs,
                "runtime_statistic": "median",
                "pinned_cpu": self.pin_cpu,
                "expected_stdout": expected_outcome.stdout,
                "expected_stderr": expected_outcome.stderr,
            },
        )

    def evaluate_baseline(
        self,
        spec: BenchmarkSpec,
        level: str,
        *,
        label: str | None = None,
    ) -> CandidateMetrics:
        run_directory = self.output_root / spec.program_id / (label or f"baseline-{level}")
        run_directory.mkdir(parents=True, exist_ok=True)
        _, reference, _ = self._compile_reference(spec, run_directory)
        bitcode_path, bitcode_seconds, source_stderr = self.compile_source_to_bitcode(
            spec, run_directory / "input.bc"
        )
        started = time.perf_counter()
        executable = run_directory / "baseline-executable"
        process = subprocess.run(
            [
                str(self.clang),
                str(bitcode_path),
                f"-{level}",
                *(str(library) for library in spec.libraries),
                "-o",
                str(executable),
            ],
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        compilation_seconds = time.perf_counter() - started
        if process.returncode != 0:
            raise RuntimeError(
                f"baseline -{level} compilation failed: {process.stderr.strip()}"
            )
        verifier = subprocess.run(
            [str(self.opt), "-passes=verify", str(bitcode_path), "-disable-output"],
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        for _ in range(self.warmup_runs):
            self._run_executable(executable, spec)
        outcomes = [self._run_executable(executable, spec) for _ in range(self.timed_runs)]
        samples = tuple(outcome.elapsed_seconds for outcome in outcomes)
        correct = all(
            outcome.return_code == reference.return_code
            and outcome.stdout == reference.stdout
            and outcome.stderr == reference.stderr
            and not outcome.timed_out
            for outcome in outcomes
        )
        return CandidateMetrics(
            program_id=spec.program_id,
            executable_path=str(executable),
            runtime_seconds=statistics.median(samples) if samples else float("inf"),
            runtime_samples=samples,
            executable_size_bytes=executable.stat().st_size,
            compilation_seconds=compilation_seconds,
            optimization_seconds=compilation_seconds,
            correctness=correct,
            verifier_success=verifier.returncode == 0,
            exit_code=outcomes[0].return_code,
            expected_exit_code=reference.return_code,
            output_matches=correct,
            stderr=outcomes[0].stderr,
            metadata={
                "method": f"llvm-{level}",
                "level": level,
                "source_to_bitcode_seconds": bitcode_seconds,
                "compiler_stderr": source_stderr,
                "source_sha256": hashlib.sha256(spec.source.read_bytes()).hexdigest(),
                "warmup_runs": self.warmup_runs,
                "timed_runs": self.timed_runs,
                "runtime_statistic": "median",
                "pinned_cpu": self.pin_cpu,
                "baseline_linked_with": f"-{level}",
            },
        )

    def write_metrics(
        self, metrics: CandidateMetrics, output_path: str | Path
    ) -> None:
        ArtifactManager.append_jsonl(output_path, metrics.as_dict())
