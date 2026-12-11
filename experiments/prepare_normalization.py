from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv


def prepare_normalizer(
    *,
    compiler_path: str,
    benchmarks_path: str,
    environment_path: str,
    output_path: str,
    artifact_root: str,
    program_ids: Sequence[str] | None = None,
) -> Path:
    compiler = CompilerConfig.load(compiler_path)
    catalog = BenchmarkCatalog(benchmarks_path)
    train_programs = list(
        (program.program_id for program in catalog.for_split("train"))
        if program_ids is None
        else program_ids
    )
    if not train_programs:
        raise RuntimeError("No training programs are available for normalization")
    settings = EnvironmentSettings.load(environment_path).with_overrides(
        {"warmup_runs": 0, "timed_runs": 1, "compilation_budget_seconds": 100.0}
    )
    rows: list[list[float]] = []
    environment = LLVMOptimizationEnv(
        compiler,
        catalog,
        settings,
        programs=train_programs,
        artifact_root=artifact_root,
    )
    for program_id in train_programs:
        environment.reset(seed=0, options={"program_id": program_id})
        rows.append(environment.raw_observation_for_normalization())
        for action in range(environment.pass_action_count):
            environment.reset(seed=action + 1, options={"program_id": program_id})
            _, _, _, truncated, _ = environment.step(action)
            rows.append(environment.raw_observation_for_normalization())
            if not truncated and environment.steps != 1:
                raise RuntimeError("Normalizer sampling expected exactly one action")
    normalizer = ObservationNormalizer.fit(rows)
    destination = normalizer.save(output_path)
    Path(output_path).with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "training_programs": train_programs,
                "rows": len(rows),
                "observation_dimension": environment.observation_dim,
                "dynamic_features": settings.use_dynamic_features,
                "normalization_source": (
                    "train split only"
                    if program_ids is None
                    else "explicit family-fold training set"
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compiler", default="configs/compiler.yaml")
    parser.add_argument("--benchmarks", default="configs/benchmarks.yaml")
    parser.add_argument("--environment", default="configs/environment.yaml")
    parser.add_argument("--output", default="experiments/normalizers/train-split.json")
    parser.add_argument("--artifacts", default="experiments/artifacts/normalization")
    arguments = parser.parse_args()
    output = prepare_normalizer(
        compiler_path=arguments.compiler,
        benchmarks_path=arguments.benchmarks,
        environment_path=arguments.environment,
        output_path=arguments.output,
        artifact_root=arguments.artifacts,
    )
    print(output)


if __name__ == "__main__":
    main()
