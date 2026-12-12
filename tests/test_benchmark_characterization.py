from __future__ import annotations

import math
import unittest

from environment.benchmark_characterization import aggregate_runtime


class BenchmarkCharacterizationTests(unittest.TestCase):
    def test_aggregate_runtime_reports_median_cv_and_stability(self) -> None:
        samples = (1.0, 1.0, 1.0, 1.0)
        median, cv, stable = aggregate_runtime(samples, 0.0)
        self.assertEqual(1.0, median)
        self.assertEqual(0.0, cv)
        self.assertTrue(stable)

        median, cv, stable = aggregate_runtime((1.0, 2.0, 3.0), 0.1)
        self.assertEqual(2.0, median)
        self.assertTrue(math.isclose(cv, 0.408248290463863, rel_tol=1e-12))
        self.assertFalse(stable)

    def test_aggregate_runtime_validates_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one"):
            aggregate_runtime((), 0.05)
        with self.assertRaisesRegex(ValueError, "finite"):
            aggregate_runtime((1.0, float("nan")), 0.05)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            aggregate_runtime((1.0,), -0.01)


if __name__ == "__main__":
    unittest.main()
