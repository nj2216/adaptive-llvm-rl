from __future__ import annotations

import math
from dataclasses import dataclass

from .benchmark_runner import CandidateMetrics


@dataclass(frozen=True)
class RewardWeights:
    runtime: float
    size: float
    compilation: float

    def __post_init__(self) -> None:
        values = (self.runtime, self.size, self.compilation)
        if any(value < 0.0 for value in values):
            raise ValueError("Reward weights cannot be negative")
        if not math.isclose(sum(values), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Reward weights must sum to one")

    def scalar_quality(
        self,
        candidate: CandidateMetrics,
        reference: CandidateMetrics,
        cumulative_compilation_seconds: float,
        compilation_budget_seconds: float,
    ) -> float:
        runtime_ratio = (candidate.runtime_seconds + 1e-12) / (
            reference.runtime_seconds + 1e-12
        )
        size_ratio = (candidate.executable_size_bytes + 1.0) / (
            reference.executable_size_bytes + 1.0
        )
        compile_ratio = cumulative_compilation_seconds / max(
            compilation_budget_seconds, 1e-12
        )
        return (
            -self.runtime * math.log(runtime_ratio)
            - self.size * math.log(size_ratio)
            - self.compilation * compile_ratio
        )


class RewardCalculator:
    def __init__(self, weights: RewardWeights, compilation_budget_seconds: float) -> None:
        self.weights = weights
        self.compilation_budget_seconds = compilation_budget_seconds

    def runtime_improvement(
        self, reference: CandidateMetrics, candidate: CandidateMetrics
    ) -> float:
        return (reference.runtime_seconds - candidate.runtime_seconds) / max(
            reference.runtime_seconds, 1e-12
        )

    def compilation_cost_ratio(self, compilation_seconds: float) -> float:
        return compilation_seconds / max(self.compilation_budget_seconds, 1e-12)

    def failure_penalty(self, base_penalty: float, compilation_seconds: float) -> float:
        return base_penalty - self.weights.compilation * self.compilation_cost_ratio(
            compilation_seconds
        )

    def incremental(
        self,
        reference: CandidateMetrics,
        previous: CandidateMetrics,
        candidate: CandidateMetrics,
        incremental_compilation_seconds: float,
    ) -> float:
        runtime_improvement = (
            previous.runtime_seconds - candidate.runtime_seconds
        ) / max(reference.runtime_seconds, 1e-12)
        size_improvement = (
            previous.executable_size_bytes - candidate.executable_size_bytes
        ) / max(reference.executable_size_bytes, 1.0)
        return (
            self.weights.runtime * runtime_improvement
            + self.weights.size * size_improvement
            - self.weights.compilation
            * self.compilation_cost_ratio(incremental_compilation_seconds)
        )
