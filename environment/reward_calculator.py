from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
        runtime_improvement = (
            reference.runtime_seconds - candidate.runtime_seconds
        ) / max(reference.runtime_seconds, 1e-12)
        size_improvement = (
            reference.executable_size_bytes - candidate.executable_size_bytes
        ) / max(reference.executable_size_bytes, 1)
        compile_ratio = cumulative_compilation_seconds / max(
            compilation_budget_seconds, 1e-12
        )
        return (
            self.runtime * runtime_improvement
            + self.size * size_improvement
            - self.compilation * compile_ratio
        )


class RewardCalculator:
    def __init__(self, weights: RewardWeights, compilation_budget_seconds: float) -> None:
        self.weights = weights
        self.compilation_budget_seconds = compilation_budget_seconds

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
        ) / max(reference.executable_size_bytes, 1)
        compile_cost = incremental_compilation_seconds / max(
            self.compilation_budget_seconds, 1e-12
        )
        return (
            self.weights.runtime * runtime_improvement
            + self.weights.size * size_improvement
            - self.weights.compilation * compile_cost
        )

    def terminal(
        self,
        reference: CandidateMetrics,
        best: CandidateMetrics,
        remaining_budget_fraction: float,
        terminal_bonus: float,
    ) -> float:
        runtime_improvement = max(
            0.0,
            (reference.runtime_seconds - best.runtime_seconds)
            / max(reference.runtime_seconds, 1e-12),
        )
        return (
            terminal_bonus
            * runtime_improvement
            * max(0.0, min(1.0, remaining_budget_fraction))
        )
