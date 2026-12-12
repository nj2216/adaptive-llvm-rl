from __future__ import annotations

import argparse
import csv
import os
import shutil
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from tqdm import tqdm
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from .benchmark_catalog import BenchmarkCatalog, BenchmarkSpec


DEFAULT_TIMED_RUNS = 12
DEFAULT_RUNS_PER_SAMPLE = 16
DEFAULT_STABILITY_CV_THRESHOLD = 0.05
DEFAULT_BUILD_DIRECTORY = Path("build/benchmark-characterization")
LOCAL_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class CharacterizationRow:
    program_id: str
    split: str
    family: str
    workload_description: str
    input_scale: str
    arithmetic_domain: str
    compiler: str
    affinity_cpu: int | None
    optimization_level: str
    workload_scale: int
    warmup_runs: int
    timed_runs: int
    runs_per_sample: int
    median_runtime_seconds: float
    runtime_cv: float
    stability_cv_threshold: float
    stable: bool
    output_consistent: bool
    exit_code: int
    checksum: str

    def as_csv_row(self) -> dict[str, str | int | float | bool]:
        return asdict(self)


def aggregate_runtime(
    samples: Sequence[float], stability_cv_threshold: float
) -> tuple[float, float, bool]:
    if not samples:
        raise ValueError("At least one runtime sample is required")
    if stability_cv_threshold < 0:
        raise ValueError("stability_cv_threshold must be nonnegative")
    values = tuple(float(sample) for sample in samples)
    if any(value < 0 or not value < float("inf") for value in values):
        raise ValueError("Runtime samples must be finite and nonnegative")
    median = statistics.median(values)
    mean = statistics.fmean(values)
    cv = statistics.pstdev(values) / mean if mean else 0.0
    return median, cv, cv <= stability_cv_threshold


def _run_program(
    executable: Path,
    spec: BenchmarkSpec,
    timeout_seconds: float,
    root: Path,
    affinity_cpu: int | None,
) -> tuple[float, int, str, str]:
    started = time.perf_counter()
    command = [str(executable), *spec.arguments]
    if affinity_cpu is not None:
        taskset = shutil.which("taskset")
        if taskset is None:
            raise RuntimeError("CPU affinity requested, but taskset is unavailable")
        command = [taskset, "-c", str(affinity_cpu), *command]
    process = subprocess.run(
        command,
        cwd=root,
        input=spec.stdin,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
        env={**os.environ, "LC_ALL": "C"},
    )
    return (
        time.perf_counter() - started,
        process.returncode,
        process.stdout,
        process.stderr,
    )


class BenchmarkCharacterizer:
    def __init__(
        self,
        catalog: BenchmarkCatalog,
        *,
        compiler: str = "gcc",
        build_directory: str | Path = DEFAULT_BUILD_DIRECTORY,
        root: str | Path = ".",
        warmup_runs: int = 1,
        timed_runs: int = DEFAULT_TIMED_RUNS,
        runs_per_sample: int = DEFAULT_RUNS_PER_SAMPLE,
        timeout_seconds: float | None = None,
        stability_cv_threshold: float = DEFAULT_STABILITY_CV_THRESHOLD,
        workload_scale: int = 1,
        affinity_cpu: int | None = 0,
    ) -> None:
        if warmup_runs < 0 or timed_runs < 1:
            raise ValueError("warmup_runs must be nonnegative and timed_runs positive")
        if runs_per_sample < 1:
            raise ValueError("runs_per_sample must be positive")
        if workload_scale < 1:
            raise ValueError("workload_scale must be at least 1")
        if stability_cv_threshold < 0:
            raise ValueError("stability_cv_threshold must be nonnegative")
        self.catalog = catalog
        self.compiler = compiler
        self.root = Path(root).resolve()
        build_path = Path(build_directory)
        self.build_directory = (
            build_path if build_path.is_absolute() else self.root / build_path
        )
        self.warmup_runs = warmup_runs
        self.timed_runs = timed_runs
        self.runs_per_sample = runs_per_sample
        self.timeout_seconds = (
            catalog.timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        self.stability_cv_threshold = stability_cv_threshold
        self.workload_scale = workload_scale
        self.affinity_cpu = affinity_cpu

    def _compile(self, spec: BenchmarkSpec) -> Path:
        self.build_directory.mkdir(parents=True, exist_ok=True)
        executable = self.build_directory / spec.program_id
        command = [
            self.compiler,
            "-O0",
            f"-DWORKLOAD_SCALE={self.workload_scale}",
            *(str(source) for source in spec.sources),
            *(f"-I{directory}" for directory in spec.include_dirs),
            *(f"-D{define}" for define in spec.defines),
            *(str(library) for library in spec.libraries),
            "-o",
            str(executable),
        ]
        process = subprocess.run(
            command,
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        if process.returncode != 0:
            raise RuntimeError(
                f"O0 compilation failed for {spec.program_id}: "
                f"{process.stderr.strip()}"
            )
        return executable

    def characterize(self, spec: BenchmarkSpec) -> CharacterizationRow:
        executable = self._compile(spec)
        for _ in range(self.warmup_runs):
            _run_program(
                executable,
                spec,
                self.timeout_seconds,
                self.root,
                self.affinity_cpu,
            )
        batched = []
        for _ in range(self.timed_runs):
            inner = [
                _run_program(
                    executable,
                    spec,
                    self.timeout_seconds,
                    self.root,
                    self.affinity_cpu,
                )
                for _ in range(self.runs_per_sample)
            ]
            expected_inner = inner[0][1:]
            if any(outcome[1:] != expected_inner for outcome in inner[1:]):
                raise RuntimeError(
                    f"Nondeterministic output inside one sample for "
                    f"{spec.program_id}"
                )
            batched.append(
                (
                    statistics.median(outcome[0] for outcome in inner),
                    *inner[0][1:],
                )
            )
        outcomes = batched
        samples = tuple(outcome[0] for outcome in outcomes)
        median, cv, stable = aggregate_runtime(
            samples, self.stability_cv_threshold
        )
        expected = outcomes[0][1:]
        output_consistent = all(outcome[1:] == expected for outcome in outcomes[1:])
        return CharacterizationRow(
            program_id=spec.program_id,
            split=str(spec.split),
            family=spec.family,
            workload_description=spec.workload_description,
            input_scale=spec.input_scale,
            arithmetic_domain=spec.arithmetic_domain,
            compiler=self.compiler,
            affinity_cpu=self.affinity_cpu,
            optimization_level="O0",
            workload_scale=self.workload_scale,
            warmup_runs=self.warmup_runs,
            timed_runs=self.timed_runs,
            runs_per_sample=self.runs_per_sample,
            median_runtime_seconds=median,
            runtime_cv=cv,
            stability_cv_threshold=self.stability_cv_threshold,
            stable=stable and output_consistent,
            output_consistent=output_consistent,
            exit_code=outcomes[0][1],
            checksum=outcomes[0][2].strip(),
        )


def write_csv(
    rows: Sequence[CharacterizationRow], output_path: str | Path
) -> Path:
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = list(CharacterizationRow.__dataclass_fields__)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row.as_csv_row() for row in rows)
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    from .benchmark_catalog import BenchmarkCatalog

    parser = argparse.ArgumentParser(
        description="Characterize deterministic benchmark workloads at -O0."
    )
    parser.add_argument("--benchmarks", default="configs/benchmarks.yaml")
    parser.add_argument("--compiler", default="gcc")
    parser.add_argument(
        "--output", default="reports/benchmark_characterization.csv"
    )
    parser.add_argument(
        "--build-directory", default=str(DEFAULT_BUILD_DIRECTORY)
    )
    parser.add_argument("--timed-runs", type=int, default=DEFAULT_TIMED_RUNS)
    parser.add_argument(
        "--runs-per-sample", type=int, default=DEFAULT_RUNS_PER_SAMPLE
    )
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument(
        "--stability-cv-threshold",
        type=float,
        default=DEFAULT_STABILITY_CV_THRESHOLD,
    )
    parser.add_argument("--workload-scale", type=int, default=1)
    parser.add_argument(
        "--affinity-cpu",
        type=int,
        help="pin timed executions to one CPU (default: 0; -1 disables)",
        default=0,
    )
    parser.add_argument(
        "--split",
        action="append",
        choices=(*LOCAL_SPLITS, "external", "all"),
        help="split to characterize; repeatable (default: local splits)",
    )
    arguments = parser.parse_args(argv)
    requested_splits = tuple(arguments.split or LOCAL_SPLITS)
    if "all" in requested_splits:
        requested_splits = (*LOCAL_SPLITS, "external")

    root = Path.cwd().resolve()
    catalog = BenchmarkCatalog(arguments.benchmarks)
    characterizer = BenchmarkCharacterizer(
        catalog,
        compiler=arguments.compiler,
        build_directory=arguments.build_directory,
        root=root,
        warmup_runs=arguments.warmup_runs,
        timed_runs=arguments.timed_runs,
        runs_per_sample=arguments.runs_per_sample,
        stability_cv_threshold=arguments.stability_cv_threshold,
        workload_scale=arguments.workload_scale,
        affinity_cpu=(
            None if arguments.affinity_cpu < 0 else arguments.affinity_cpu
        ),
    )
    selected = [
        spec for spec in catalog.programs
        if spec.split in requested_splits
    ]
    rows = []
    for spec in tqdm(selected, desc="Benchmark characterization", unit="program"):
        row = characterizer.characterize(spec)
        rows.append(row)
        tqdm.write(
            f"[characterization] {spec.program_id}: "
            f"median={row.median_runtime_seconds:.6f}s stable={row.stable}"
        )
    write_csv(rows, arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
