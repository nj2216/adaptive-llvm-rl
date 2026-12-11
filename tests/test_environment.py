from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv
from environment.reward_calculator import RewardWeights


ROOT = Path(__file__).resolve().parents[1]


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (ROOT / "build/llvm/AmoFeatures.so").is_file():
            raise unittest.SkipTest("LLVM feature plugin has not been built")
        cls.compiler = CompilerConfig.load(ROOT / "configs/compiler.yaml")
        cls.catalog = BenchmarkCatalog(ROOT / "configs/benchmarks.yaml")
        cls.settings = EnvironmentSettings.load(
            ROOT / "configs/environment.yaml"
        ).with_overrides(
            {
                "warmup_runs": 0,
                "timed_runs": 1,
                "max_actions": 2,
                "compilation_budget_seconds": 100.0,
            }
        )

    def _environment(self, root: str) -> LLVMOptimizationEnv:
        return LLVMOptimizationEnv(
            self.compiler,
            self.catalog,
            self.settings,
            programs=["fibonacci-dp"],
            artifact_root=root,
        )

    def test_reset_step_stop_and_best_candidate_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            environment = self._environment(temporary)
            observation, info = environment.reset(
                seed=7, options={"program_id": "fibonacci-dp"}
            )
            self.assertTrue(environment.observation_space.contains(observation))
            self.assertEqual(environment.observation_dim, len(observation))
            self.assertEqual(0, info["step"])

            observation, reward, terminated, truncated, info = environment.step(0)
            self.assertIsInstance(reward, float)
            self.assertFalse(terminated)
            self.assertFalse(truncated)
            self.assertTrue(info["correctness"])
            self.assertEqual(["instcombine"], info["actions"])
            self.assertIn("search_compile_cost_seconds", info)
            self.assertIn("final_program_compilation_seconds", info)
            self.assertGreaterEqual(
                info["search_compile_cost_seconds"],
                info["final_program_compilation_seconds"],
            )
            self.assertTrue(Path(info["best_bitcode"]).is_file())

            observation, reward, terminated, truncated, info = environment.step(
                environment.stop_action
            )
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertTrue(info["stopped"])
            environment.close()

    def test_action_budget_truncates_without_corrupting_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            settings = self.settings.with_overrides(
                {"max_actions": 1, "compilation_budget_seconds": 100.0}
            )
            environment = LLVMOptimizationEnv(
                self.compiler,
                self.catalog,
                settings,
                programs=["fibonacci-dp"],
                artifact_root=temporary,
            )
            environment.reset(seed=11)
            _, _, terminated, truncated, info = environment.step(1)
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertTrue(info["correctness"])
            self.assertEqual(1, info["step"])

    def test_static_feature_mode_freezes_ir_observation_and_dynamic_delta(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            settings = self.settings.with_overrides({"use_dynamic_features": False})
            environment = LLVMOptimizationEnv(
                self.compiler,
                self.catalog,
                settings,
                programs=["fibonacci-dp"],
                artifact_root=temporary,
            )
            environment.reset(seed=3)
            initial = environment.raw_observation_for_normalization()
            environment.step(0)
            transformed = environment.raw_observation_for_normalization()
            self.assertEqual(initial[: environment.feature_dim], transformed[: environment.feature_dim])
            self.assertEqual(
                [0.0] * environment.feature_dim,
                transformed[environment.feature_dim : 2 * environment.feature_dim],
            )

    def test_no_history_mode_zeros_counts_and_previous_action(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            settings = self.settings.with_overrides({"use_pass_history": False})
            environment = LLVMOptimizationEnv(
                self.compiler,
                self.catalog,
                settings,
                programs=["fibonacci-dp"],
                artifact_root=temporary,
            )
            environment.reset(seed=5)
            environment.step(0)
            raw = environment.raw_observation_for_normalization()
            history_start = 2 * environment.feature_dim
            history_end = history_start + environment.pass_action_count
            previous_end = history_end + len(environment.action_names)
            self.assertEqual(
                [0.0] * (previous_end - history_start),
                raw[history_start:previous_end],
            )

    def test_normalizer_is_persisted_and_reward_weights_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            normalizer = ObservationNormalizer.fit(
                [[1.0, 3.0, 5.0], [3.0, 5.0, 7.0]]
            )
            path = normalizer.save(Path(temporary) / "normalizer.json")
            restored = ObservationNormalizer.load(path)
            self.assertAlmostEqual(0.0, restored.transform([2.0, 4.0, 6.0])[0])
            with self.assertRaises(ValueError):
                RewardWeights(0.5, 0.3, 0.3)


if __name__ == "__main__":
    unittest.main()
