from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from environment.config import CompilerConfig
from environment.feature_extractor import FeatureExtractor
from environment.pass_executor import PassExecutor


ROOT = Path(__file__).resolve().parents[1]


class LLVMToolchainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = CompilerConfig.load(ROOT / "configs/compiler.yaml")
        cls.fixture = ROOT / "tests/fixtures/feature_sample.c"
        if not cls.config.feature_plugin_path().is_file():
            raise unittest.SkipTest("LLVM feature plugin has not been built")

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.bitcode = self.directory / "sample.bc"
        subprocess.run(
            [
                str(self.config.llvm_path("clang")),
                "-O0",
                "-Xclang",
                "-disable-O0-optnone",
                "-emit-llvm",
                "-c",
                str(self.fixture),
                "-o",
                str(self.bitcode),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_feature_extractor_has_dynamic_loop_and_cfg_features(self) -> None:
        output = self.directory / "features.json"
        features = FeatureExtractor(self.config).extract(self.bitcode, output)
        self.assertEqual(1, features["schema_version"])
        self.assertEqual(2, features["defined_function_count"])
        self.assertEqual(1, features["loop_count"])
        self.assertGreater(features["cfg_edge_count"], 0)
        self.assertEqual(features, json.loads(output.read_text(encoding="utf-8")))

    def test_each_configured_pass_is_executed_and_verified(self) -> None:
        executor = PassExecutor(self.config)
        current = self.bitcode
        for index, action in enumerate(self.config.actions[:-1]):
            output = self.directory / f"step-{index:02d}.bc"
            result = executor.execute(current, str(action["name"]), output)
            self.assertTrue(result.success, result)
            self.assertTrue(result.verifier_success)
            self.assertGreaterEqual(result.optimization_remark_count, 0)
            self.assertTrue(output.is_file())
            current = output

    def test_invalid_action_and_same_path_fail_explicitly(self) -> None:
        executor = PassExecutor(self.config)
        with self.assertRaises(KeyError):
            executor.execute(self.bitcode, "not-a-pass", self.directory / "bad.bc")
        with self.assertRaises(ValueError):
            executor.execute(self.bitcode, "stop", self.directory / "stop.bc")
        with self.assertRaises(ValueError):
            executor.execute(self.bitcode, "instcombine", self.bitcode)


if __name__ == "__main__":
    unittest.main()
