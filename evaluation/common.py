from __future__ import annotations

from typing import Any

from environment.benchmark_catalog import BenchmarkSpec
from environment.benchmark_runner import CandidateMetrics
from environment.llvm_env import LLVMOptimizationEnv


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
        "split": program.split,
        "correctness": metrics.correctness,
        "runtime_seconds": metrics.runtime_seconds,
        "runtime_samples": list(metrics.runtime_samples),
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
                "search_wall_seconds": environment.episode_wall_seconds,
                "search_compiler_seconds": environment.cumulative_compilation_seconds,
                "final_compilation_seconds": environment.best_metrics.compilation_seconds,
                "pass_compiler_seconds": environment.cumulative_pass_seconds,
                "search_budget_seconds": environment.settings.compilation_budget_seconds,
                "search_budget_utilization": (
                    environment.cumulative_compilation_seconds
                    / max(environment.settings.compilation_budget_seconds, 1e-12)
                ),
                "generation_compilation_seconds": (
                    environment.best_metrics.compilation_seconds
                ),
                "best_discovery_compiler_seconds": (
                    environment.best_cumulative_compilation_seconds
                ),
                "best_bitcode": str(environment.best_bitcode),
                "best_score": environment.best_score,
            }
        )
    if (
        reference is not None
        and reference.correctness
        and metrics.correctness
    ):
        record.update(
            {
                "reference_runtime_seconds": reference.runtime_seconds,
                "runtime_savings_seconds": (
                    reference.runtime_seconds - metrics.runtime_seconds
                ),
                "speedup": reference.runtime_seconds / metrics.runtime_seconds,
                "normalized_runtime_improvement": (
                    reference.runtime_seconds - metrics.runtime_seconds
                )
                / max(reference.runtime_seconds, 1e-12),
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
    attempted_actions = len(record.get("actions", ()))
    record["invalid_candidate_rate"] = (
        float(record.get("failed_candidate_attempts", 0))
        / max(float(attempted_actions), 1.0)
    )
    return record
