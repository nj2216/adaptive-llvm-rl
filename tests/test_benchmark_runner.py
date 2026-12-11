from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from environment.benchmark_catalog import BenchmarkCatalog
from environment.benchmark_runner import BenchmarkRunner
from environment.config import CompilerConfig


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compiler = CompilerConfig.load(ROOT / "configs/compiler.yaml")
        cls.catalog = BenchmarkCatalog(ROOT / "configs/benchmarks.yaml")

    def test_all_local_programs_compile_verify_run_and_match_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            runner = BenchmarkRunner(
                self.compiler,
                output_root=temporary,
                warmup_runs=0,
                timed_runs=1,
                timeout_seconds=10,
            )
            for spec in self.catalog.programs:
                with self.subTest(program=spec.program_id):
                    bitcode, _, _ = runner.compile_source_to_bitcode(
                        spec, Path(temporary) / f"{spec.program_id}.bc"
                    )
                    metrics = runner.evaluate_bitcode(
                        spec, bitcode, label="unoptimized", metadata={"test": True}
                    )
                    self.assertTrue(metrics.verifier_success)
                    self.assertTrue(metrics.correctness, metrics)
                    self.assertGreater(metrics.executable_size_bytes, 0)
                    self.assertGreater(len(metrics.runtime_samples), 0)

    def test_optimization_level_baseline_is_measured(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            runner = BenchmarkRunner(
                self.compiler,
                output_root=temporary,
                warmup_runs=0,
                timed_runs=1,
            )
            metrics = runner.evaluate_baseline(
                self.catalog.get("fibonacci-dp"), "O2", label="o2"
            )
            self.assertTrue(metrics.correctness)
            self.assertTrue(metrics.verifier_success)
            self.assertEqual("O2", metrics.metadata["level"])


if __name__ == "__main__":
    unittest.main()
