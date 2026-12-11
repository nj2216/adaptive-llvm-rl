from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import yaml

from environment.benchmark_catalog import BenchmarkCatalog
from environment.benchmark_runner import BenchmarkRunner, CandidateMetrics
from environment.config import CompilerConfig
from environment.reward_calculator import RewardCalculator, RewardWeights
from evaluation.common import load_reference_metrics, save_reference_metrics, result_record
from evaluation.statistical_analysis import per_program_summary


def validate_protocol(*, output_path: str = "experiments/results/protocol_validation.json") -> Path:
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, details: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": details})

    with Path("configs/experiments.yaml").open("r", encoding="utf-8") as stream:
        experiment = yaml.safe_load(stream)["study"]
    with Path("configs/environment.yaml").open("r", encoding="utf-8") as stream:
        environment = yaml.safe_load(stream)
    with Path("configs/ablations.yaml").open("r", encoding="utf-8") as stream:
        ablations = yaml.safe_load(stream)

    seeds = experiment["seeds"]
    measurement = environment["measurement"]
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    split_counts = {
        split: len(catalog.for_split(split))
        for split in ("train", "validation", "test", "external")
    }
    record("ten_independent_seeds", len(seeds) == 10 and len(set(seeds)) == 10, seeds)
    record(
        "measurement_protocol",
        measurement["warmup_runs"] == 2
        and measurement["timed_runs"] == 12
        and measurement["pin_cpu"] is not None,
        measurement,
    )
    record(
        "benchmark_count_and_splits",
        len(catalog.programs) == 22
        and split_counts == {"train": 10, "validation": 4, "test": 6, "external": 2},
        split_counts,
    )
    record(
        "unique_source_identities",
        len({program.source.resolve() for program in catalog.programs}) == 22,
        sorted(str(program.source) for program in catalog.programs),
    )
    record(
        "reward_tuning_excludes_test",
        set(ablations["evaluation_splits"]).isdisjoint({"test", "external"}),
        ablations["evaluation_splits"],
    )
    record(
        "search_budgets",
        tuple(experiment["search_budgets_seconds"])
        == (0.1, 0.25, 0.5, 1.0),
        experiment["search_budgets_seconds"],
    )

    compiler = CompilerConfig.load("configs/compiler.yaml")
    with tempfile.TemporaryDirectory() as temporary:
        runner = BenchmarkRunner(
            compiler,
            output_root=temporary,
            warmup_runs=2,
            timed_runs=12,
            timeout_seconds=10,
            pin_cpu="auto",
        )
        program = catalog.get("small-checksum")
        reference = runner.evaluate_reference(program, label="protocol-reference")
        row = result_record(
            method="llvm-O0",
            seed=None,
            metrics=reference,
            program=program,
            reference=reference,
        )
        record(
            "o0_exact_unit_speedup",
            row["speedup"] == 1.0 and len(reference.runtime_samples) == 12,
            {
                "speedup": row["speedup"],
                "runtime_samples": len(reference.runtime_samples),
            },
        )
        reference_path = save_reference_metrics(
            Path(temporary) / "reference.jsonl", [reference]
        )
        restored = load_reference_metrics(reference_path)[program.program_id]
        restored_row = result_record(
            method="llvm-O0-restored",
            seed=None,
            metrics=restored,
            program=program,
            reference=restored,
        )
        record(
            "shared_reference_round_trip",
            restored.runtime_seconds == reference.runtime_seconds
            and restored.runtime_samples == reference.runtime_samples
            and restored_row["speedup"] == 1.0,
            {
                "original_median": reference.runtime_seconds,
                "restored_median": restored.runtime_seconds,
            },
        )

    weights = RewardWeights(0.48, 0.32, 0.2)
    reward = RewardCalculator(weights, 1.0)
    failed_penalty = reward.failure_penalty(-2.0, 0.1)
    record(
        "failed_candidate_compile_cost_accounted",
        failed_penalty < -2.0,
        {"base_penalty": -2.0, "actual_reward": failed_penalty},
    )
    synthetic = [
        {
            "method": "synthetic",
            "program_id": "program-one",
            "seed": seed,
            "family": "family",
            "workload_family": "family",
            "split": "test",
            "speedup": 1.0 + seed / 100.0,
            "runtime_seconds": 1.0,
            "runtime_mad_seconds": 0.1,
            "executable_size_bytes": 100,
            "compilation_seconds": 0.2,
            "optimization_seconds": 0.1,
            "generation_compilation_seconds": 0.2,
            "size_reduction": 0.0,
            "compile_overhead": 0.0,
            "correctness": True,
            "search_wall_seconds": 0.1,
            "candidate_evaluations": 1,
            "failed_candidate_attempts": 0,
            "invalid_candidate_rate": 0.0,
        }
        for seed in (1, 2, 3)
    ]
    summarized = per_program_summary(synthetic)
    record(
        "timed_runs_are_not_independent_programs",
        len(summarized) == 1 and summarized[0]["program_count"] == 1
        if "program_count" in summarized[0]
        else len(summarized) == 1,
        {"raw_rows": len(synthetic), "independent_units": len(summarized)},
    )

    failed = [item for item in checks if not item["passed"]]
    payload = {
        "all_passed": not failed,
        "passed": len(checks) - len(failed),
        "failed": len(failed),
        "checks": checks,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if failed:
        raise RuntimeError(
            "Protocol checks failed: "
            + ", ".join(str(item["name"]) for item in failed)
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", default="experiments/results/protocol_validation.json"
    )
    arguments = parser.parse_args()
    print(validate_protocol(output_path=arguments.output))


if __name__ == "__main__":
    main()
