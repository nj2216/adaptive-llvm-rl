from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Sequence

from environment.benchmark_catalog import BenchmarkSpec
from environment.benchmark_runner import CandidateMetrics
from environment.llvm_env import LLVMOptimizationEnv


def save_reference_metrics(
    path: str | Path, references: Sequence[CandidateMetrics]
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(reference.as_dict()) + "\n" for reference in references),
        encoding="utf-8",
    )
    return output


def load_reference_metrics(path: str | Path) -> dict[str, CandidateMetrics]:
    values: dict[str, CandidateMetrics] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        value["runtime_samples"] = tuple(float(item) for item in value["runtime_samples"])
        reference = CandidateMetrics(**value)
        values[reference.program_id] = reference
    return values


def result_record(
    *,
    method: str,
    seed: int | None,
    metrics: CandidateMetrics | None,
    program: BenchmarkSpec,
    environment: LLVMOptimizationEnv | None = None,
    reference: CandidateMetrics | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if metrics is None and environment is not None:
        metrics = environment.best_metrics
    if metrics is None:
        raise ValueError("A result record requires measured metrics or an environment")
    record = {
        "method": method,
        "seed": seed,
        "program_id": program.program_id,
        "family": program.family,
        "workload_family": program.workload_family,
        "split": program.split,
        "correctness": metrics.correctness,
        "runtime_seconds": metrics.runtime_seconds,
        "runtime_samples": list(metrics.runtime_samples),
        "runtime_mad_seconds": (
            statistics.median(
                abs(value - metrics.runtime_seconds)
                for value in metrics.runtime_samples
            )
            if metrics.runtime_samples
            else None
        ),
        "runtime_min_seconds": (
            min(metrics.runtime_samples) if metrics.runtime_samples else None
        ),
        "runtime_max_seconds": (
            max(metrics.runtime_samples) if metrics.runtime_samples else None
        ),
        "executable_size_bytes": metrics.executable_size_bytes,
        "compilation_seconds": metrics.compilation_seconds,
        "optimization_seconds": metrics.optimization_seconds,
        "generation_compilation_seconds": metrics.compilation_seconds,
        "verifier_success": metrics.verifier_success,
        "actions": [],
        "candidate_evaluations": 1,
        "search_wall_seconds": 0.0,
        "metadata": metadata or {},
    }
    if environment is not None:
        record.update(
            {
                "actions": [environment.action_names[a] for a in environment.actions_taken],
                "episode_id": environment.episode_id,
                "best_actions": [
                    environment.action_names[a]
                    for a in environment.best_action_ids
                ],
                "best_step": environment.best_step,
                "candidate_evaluations": environment.episode_evaluations,
                "failed_candidate_attempts": environment.episode_failures,
                "invalid_candidate_rate": (
                    environment.episode_failures
                    / max(environment.episode_failures + environment.episode_evaluations, 1)
                ),
                "search_wall_seconds": environment.cumulative_compilation_seconds,
                "generation_compilation_seconds": (
                    environment.best_cumulative_compilation_seconds
                ),
                "best_bitcode": str(environment.best_bitcode),
                "best_score": environment.best_score,
            }
        )
    if reference is not None and reference.correctness:
        record.update(
            {
                "speedup": reference.runtime_seconds / metrics.runtime_seconds,
                "reference_runtime_seconds": reference.runtime_seconds,
                "reference_runtime_samples": list(reference.runtime_samples),
                "reference_measurement": reference.metadata.get(
                    "reference_measurement", "candidate"
                ),
                "size_reduction": (
                    reference.executable_size_bytes - metrics.executable_size_bytes
                )
                / reference.executable_size_bytes,
                "compile_overhead": (
                    record["generation_compilation_seconds"]
                    - reference.compilation_seconds
                )
                / max(reference.compilation_seconds, 1e-12),
            }
        )
    return record
