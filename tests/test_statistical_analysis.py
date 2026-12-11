from __future__ import annotations

import itertools
import unittest

from evaluation.statistical_analysis import wilcoxon_signed_rank_exact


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


if __name__ == "__main__":
    unittest.main()
