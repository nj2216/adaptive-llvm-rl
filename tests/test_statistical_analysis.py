from __future__ import annotations

import itertools
import unittest

from evaluation.statistical_analysis import (
    per_program_summary,
    wilcoxon_signed_rank_exact,
)


class StatisticalAnalysisTests(unittest.TestCase):
    def test_exact_signed_rank_matches_exhaustive_sign_assignments(self) -> None:
        for values in (
            [],
            [0.0, 0.0],
            [1.0, -2.0, 3.0, -4.0, 5.0],
            [0.0, 1.0, -1.0, 2.0, -2.0],
            [1.0, 1.0, -1.0],
        ):
            with self.subTest(values=values):
                statistic, p_value = wilcoxon_signed_rank_exact(values)
                nonzero = [abs(value) for value in values if value]
                ranks = [
                    1 + sum(other < value for other in nonzero)
                    + (sum(other == value for other in nonzero) - 1) / 2
                    for value in nonzero
                ]
                total_rank = sum(ranks)
                observed_positive = sum(
                    rank for rank, value in zip(ranks, (v for v in values if v))
                    if value > 0
                )
                expected_statistic = min(observed_positive, total_rank - observed_positive)
                statistics = [
                    min(positive, total_rank - positive)
                    for signs in itertools.product((0, 1), repeat=len(ranks))
                    for positive in [sum(rank * sign for rank, sign in zip(ranks, signs))]
                ]
                expected = sum(value <= expected_statistic for value in statistics) / len(statistics)
                self.assertEqual(expected_statistic, statistic)
                self.assertEqual(expected, p_value)

    def test_exact_signed_rank_scales_to_larger_benchmark_suites(self) -> None:
        statistic, p_value = wilcoxon_signed_rank_exact(list(range(1, 51)))
        self.assertEqual(0.0, statistic)
        self.assertEqual(2 / 2**50, p_value)

    def test_incorrect_candidates_are_excluded_from_performance(self) -> None:
        base = {
            "method": "ppo",
            "program_id": "program",
            "search_budget_seconds": 0.5,
            "family": "test",
            "split": "test",
            "runtime_seconds": 0.5,
            "executable_size_bytes": 100,
            "compilation_seconds": 0.1,
            "generation_compilation_seconds": 0.1,
            "search_wall_seconds": 0.5,
            "candidate_evaluations": 2,
            "invalid_candidate_rate": 0.0,
        }
        correct = {
            **base,
            "correctness": True,
            "speedup": 2.0,
            "runtime_savings_seconds": 0.5,
            "size_reduction": 0.1,
            "compile_overhead": 0.0,
        }
        incorrect = {
            **base,
            "correctness": False,
            "runtime_seconds": 0.01,
            "executable_size_bytes": 1,
        }
        row = per_program_summary([correct, incorrect])[0]
        self.assertEqual(2.0, row["speedup_geomean"])
        self.assertEqual(0.5, row["runtime_seconds_median"])
        self.assertEqual(0.5, row["correctness_rate"])


if __name__ == "__main__":
    unittest.main()
