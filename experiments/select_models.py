from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv
from evaluation.common import result_record
from evaluation.evaluate_agents import load_agent


def _geometric_mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot select a checkpoint without validation values")
    return math.exp(sum(math.log(max(value, 1e-12)) for value in values) / len(values))


def _evaluate_checkpoint(
    algorithm: str,
    checkpoint: Path,
    seed: int,
    *,
    budget_seconds: float,
    compiler_path: str,
    benchmarks_path: str,
    environment_path: str,
    agents_path: str,
    normalizer_path: str,
    artifact_root: str = "experiments/revised/artifacts/model-selection",
) -> tuple[float, list[dict[str, Any]]]:
    compiler = CompilerConfig.load(compiler_path)
    catalog = BenchmarkCatalog(benchmarks_path)
    settings = EnvironmentSettings.load(environment_path).with_overrides(
        {
            "compilation_budget_seconds": budget_seconds,
            "max_actions": 256,
        }
    )
    programs = list(catalog.for_split("validation"))
    environment = LLVMOptimizationEnv(
        compiler,
        catalog,
        settings,
        programs=[program.program_id for program in programs],
        artifact_root=(
            f"{artifact_root}/{algorithm}/"
            f"seed-{seed}/{checkpoint.stem}"
        ),
        normalizer=ObservationNormalizer.load(normalizer_path),
        seed=seed,
    )
    agent = load_agent(
        algorithm,
        checkpoint,
        environment.observation_dim,
        environment.action_space.n,
        seed,
        agents_path,
    )
    rows = []
    for program in programs:
        observation, _ = environment.reset(
            seed=seed, options={"program_id": program.program_id}
        )
        inference_seconds = 0.0
        while True:
            started = time.perf_counter()
            if algorithm == "ppo":
                action, _, _ = agent.act(observation, deterministic=True)
            else:
                action = agent.select_action(observation, explore=False)
            inference_seconds += time.perf_counter() - started
            observation, _, terminated, truncated, _ = environment.step(action)
            if terminated or truncated:
                break
        row = result_record(
            method=algorithm,
            seed=seed,
            metrics=None,
            program=program,
            environment=environment,
            reference=environment.reference_metrics,
            metadata={
                "checkpoint": str(checkpoint),
                "inference_seconds": inference_seconds,
                "selection_split": "validation",
            },
        )
        rows.append(row)
    return _geometric_mean([float(row["speedup"]) for row in rows]), rows


def select_models(
    *,
    config_path: str = "configs/experiments.yaml",
    training_manifest_path: str = "experiments/results/training.json",
    output_path: str = "experiments/results/model_selection.json",
    selected_directory: str = "experiments/checkpoints/selected",
    normalizer_path: str = "experiments/normalizers/train-split.json",
    artifact_root: str = "experiments/revised/artifacts/model-selection",
) -> Path:
    with Path(config_path).open("r", encoding="utf-8") as stream:
        study = yaml.safe_load(stream)["study"]
    training = json.loads(Path(training_manifest_path).read_text(encoding="utf-8"))
    algorithms = tuple(study["reinforcement_learning_algorithms"])
    budget = float(study["model_selection_budget_seconds"])
    selections = []
    output = Path(output_path)
    selected_root = Path(selected_directory)
    selected_root.mkdir(parents=True, exist_ok=True)
    for summary in training:
        algorithm = str(summary["algorithm"])
        if algorithm not in algorithms:
            continue
        seed = int(summary["seed"])
        candidates = list(summary.get("progressive_checkpoints", ()))
        if not candidates:
            candidates = [
                {
                    "episode": int(summary["episodes"]),
                    "checkpoint": str(summary["checkpoint"]),
                }
            ]
        scored = []
        for candidate in candidates:
            checkpoint = Path(candidate["checkpoint"])
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
            score, rows = _evaluate_checkpoint(
                algorithm,
                checkpoint,
                seed,
                budget_seconds=budget,
                compiler_path="configs/compiler.yaml",
                benchmarks_path="configs/benchmarks.yaml",
                environment_path="configs/environment.yaml",
                agents_path="configs/agents.yaml",
                normalizer_path=normalizer_path,
                artifact_root=artifact_root,
            )
            scored.append(
                {
                    "episode": int(candidate["episode"]),
                    "checkpoint": str(checkpoint),
                    "validation_speedup_geomean": score,
                    "validation_programs": len(rows),
                    "validation_rows": rows,
                }
            )
        best = max(
            scored,
            key=lambda row: (row["validation_speedup_geomean"], -row["episode"]),
        )
        frozen = selected_root / f"{algorithm}-seed-{seed}.json"
        shutil.copy2(best["checkpoint"], frozen)
        best["frozen_checkpoint"] = str(frozen)
        best["selection_budget_seconds"] = budget
        best["selection_split"] = "validation"
        best["algorithm"] = algorithm
        best["seed"] = seed
        selections.append(best)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "selection_rule": (
                    "maximum validation geometric-mean O0 speedup; "
                    "earlier episode breaks ties"
                ),
                "test_data_used": False,
                "external_data_used": False,
                "selections": selections,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--training-manifest",
        default="experiments/results/training.json",
    )
    parser.add_argument(
        "--output", default="experiments/results/model_selection.json"
    )
    arguments = parser.parse_args()
    print(
        select_models(
            training_manifest_path=arguments.training_manifest,
            output_path=arguments.output,
        )
    )


if __name__ == "__main__":
    main()
