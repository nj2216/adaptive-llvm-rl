from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .config import CompilerConfig


IR_FEATURE_NAMES = (
    "instruction_count",
    "basic_block_count",
    "defined_function_count",
    "loop_count",
    "average_loop_depth",
    "maximum_loop_depth",
    "cfg_edge_count",
    "branch_count",
    "conditional_branch_count",
    "unconditional_branch_count",
    "load_count",
    "store_count",
    "alloca_count",
    "arithmetic_count",
    "comparison_count",
    "phi_count",
    "call_count",
    "vector_instruction_count",
    "integer_instruction_count",
    "floating_point_instruction_count",
    "average_block_size",
    "memory_ratio",
    "branch_ratio",
)


class FeatureExtractionError(RuntimeError):
    pass


class FeatureExtractor:
    """Run the LLVM plugin and return stable-schema dynamic IR features."""

    def __init__(self, config: CompilerConfig) -> None:
        self.config = config
        self.opt = config.llvm_path("opt")
        self.plugin = config.feature_plugin_path()
        self.timeout = float(config.llvm.get("timeout_seconds", 15))

    def extract(
        self, bitcode_path: str | Path, output_path: str | Path | None = None
    ) -> dict[str, Any]:
        bitcode = Path(bitcode_path).resolve()
        if not bitcode.is_file():
            raise FileNotFoundError(f"Bitcode does not exist: {bitcode}")
        if not self.plugin.is_file():
            raise FileNotFoundError(
                f"Feature plugin is missing: {self.plugin}. Build with cmake --build build"
            )

        temporary_output = (
            Path(output_path).resolve()
            if output_path is not None
            else bitcode.with_suffix(bitcode.suffix + ".features.json")
        )
        temporary_output.parent.mkdir(parents=True, exist_ok=True)
        if temporary_output.exists():
            temporary_output.unlink()
        try:
            process = subprocess.run(
                [
                    str(self.opt),
                    f"-load-pass-plugin={self.plugin}",
                    "-passes=amo-features",
                    f"-amo-features-output={temporary_output}",
                    str(bitcode),
                    "-disable-output",
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise FeatureExtractionError(
                f"feature extraction timed out after {self.timeout:g} seconds"
            ) from exc
        if process.returncode != 0:
            raise FeatureExtractionError(
                f"feature extraction failed ({process.returncode}): {process.stderr.strip()}"
            )
        if not temporary_output.is_file():
            raise FeatureExtractionError("feature plugin produced no JSON output")
        try:
            values = json.loads(temporary_output.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise FeatureExtractionError(f"invalid feature JSON: {exc}") from exc
        missing = [name for name in IR_FEATURE_NAMES if name not in values]
        if values.get("schema_version") != 1 or missing:
            raise FeatureExtractionError(
                f"unexpected feature schema; missing features: {missing}"
            )
        return values

    def vector(self, bitcode_path: str | Path) -> list[float]:
        values = self.extract(bitcode_path)
        return [float(values[name]) for name in IR_FEATURE_NAMES]
