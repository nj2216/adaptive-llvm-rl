from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from environment.artifact_manager import ArtifactManager
from environment.benchmark_catalog import BenchmarkCatalog
from environment.benchmark_runner import BenchmarkRunner
from environment.config import CompilerConfig
from environment.feature_extractor import FeatureExtractor, IR_FEATURE_NAMES
from environment.llvm_env import EnvironmentSettings


def _source_hashes(spec) -> dict[str, str]:
    return {
        str(path.relative_to(Path.cwd())): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in spec.sources
    }


def _stability(samples: tuple[float, ...]) -> dict[str, Any]:
    median = statistics.median(samples)
    mad = statistics.median(abs(value - median) for value in samples)
    mean = statistics.mean(samples)
    standard_deviation = statistics.stdev(samples) if len(samples) > 1 else 0.0
    coefficient_of_variation = standard_deviation / max(mean, 1e-12)
    mad_ratio = mad / max(median, 1e-12)
    return {
        "runtime_samples": list(samples),
        "runtime_median_seconds": median,
        "runtime_mad_seconds": mad,
        "runtime_mad_ratio": mad_ratio,
        "runtime_standard_deviation_seconds": standard_deviation,
        "runtime_coefficient_of_variation": coefficient_of_variation,
        "stability_rule": "MAD ratio <= 0.15",
        "unstable": mad_ratio > 0.15,
    }


def validate_benchmarks(
    *,
    output_path: str = "experiments/results/benchmark_validation.jsonl",
    catalog_path: str = "reports/benchmark_catalog.csv",
    fail_on_unstable: bool = True,
) -> tuple[Path, Path]:
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    compiler = CompilerConfig.load("configs/compiler.yaml")
    settings = EnvironmentSettings.load("configs/environment.yaml")
    runner = BenchmarkRunner(
        compiler,
        output_root="experiments/artifacts/benchmark-validation",
        warmup_runs=settings.warmup_runs,
        timed_runs=settings.timed_runs,
        timeout_seconds=settings.timeout_seconds,
        pin_cpu=settings.pin_cpu,
    )
    extractor = FeatureExtractor(compiler)
    raw_output = Path(output_path)
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    raw_output.unlink(missing_ok=True)
    rows = []
    for spec in catalog.programs:
        bitcode, _, _ = runner.compile_source_to_bitcode(
            spec,
            Path("experiments/artifacts/benchmark-validation")
            / spec.program_id
            / "input.bc",
        )
        features = extractor.extract(bitcode)
        metrics = runner.evaluate_reference(
            spec, label="benchmark-validation-o0"
        )
        if not metrics.correctness:
            raise RuntimeError(f"Differential correctness failed for {spec.program_id}")
        stability = _stability(metrics.runtime_samples)
        source_hashes = _source_hashes(spec)
        row = {
            "program_id": spec.program_id,
            "source_hashes": source_hashes,
            "source_sha256": hashlib.sha256(
                json.dumps(source_hashes, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "family": spec.family,
            "workload_family": spec.workload_family,
            "input_size": spec.input_size,
            "description": spec.description,
            "arithmetic_type": spec.arithmetic_type,
            "split": spec.split,
            "compiler": str(runner.clang),
            "clang_version": compiler.llvm.get("version"),
            "correctness": metrics.correctness,
            "output_sha256": hashlib.sha256(
                str(metrics.metadata["expected_stdout"]).encode("utf-8")
            ).hexdigest(),
            "warmup_runs": settings.warmup_runs,
            "timed_runs": settings.timed_runs,
            **stability,
            **{name: features[name] for name in IR_FEATURE_NAMES},
            "memory_operation_count": int(features["load_count"])
            + int(features["store_count"]),
        }
        ArtifactManager.append_jsonl(raw_output, row)
        rows.append(row)

    family_counts = {
        family: sum(
            row["workload_family"] == family for row in rows
        )
        for family in catalog.workload_families()
    }
    for family, count in family_counts.items():
        if count < 1:
            raise RuntimeError(f"Workload family {family} has no represented programs")
    family_coverage = {
        family: {
            "program_count": count,
            "representation": (
                "sufficient" if count >= 3 else "limited" if count >= 2 else "single"
            ),
            "program_ids": [
                row["program_id"]
                for row in rows
                if row["workload_family"] == family
            ],
        }
        for family, count in family_counts.items()
    }
    raw_output.with_name("benchmark_family_coverage.json").write_text(
        json.dumps(family_coverage, indent=2) + "\n", encoding="utf-8"
    )

    unstable = [row["program_id"] for row in rows if row["unstable"]]
    report = Path(catalog_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "program_id",
        "source_sha256",
        "family",
        "workload_family",
        "input_size",
        "description",
        "arithmetic_type",
        "split",
        "correctness",
        "runtime_median_seconds",
        "runtime_mad_seconds",
        "runtime_mad_ratio",
        "runtime_coefficient_of_variation",
        "unstable",
        "loop_count",
        "basic_block_count",
        "instruction_count",
        "memory_operation_count",
        "branch_count",
        "conditional_branch_count",
        "integer_instruction_count",
        "floating_point_instruction_count",
    ]
    with report.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)
    if unstable and fail_on_unstable:
        raise RuntimeError(
            "Unstable benchmark timings: " + ", ".join(sorted(unstable))
        )
    return raw_output, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", default="experiments/results/benchmark_validation.jsonl"
    )
    parser.add_argument("--catalog", default="reports/benchmark_catalog.csv")
    parser.add_argument("--allow-unstable", action="store_true")
    arguments = parser.parse_args()
    for path in validate_benchmarks(
        output_path=arguments.output,
        catalog_path=arguments.catalog,
        fail_on_unstable=not arguments.allow_unstable,
    ):
        print(path)


if __name__ == "__main__":
    main()
