from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

from agents.dqn import DoubleDQNAgent, DQNAgent
from agents.ppo import PPOAgent
from agents.training import train_agent
from environment.artifact_manager import ArtifactManager
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv
from evaluation.common import load_reference_metrics, result_record, save_reference_metrics
from evaluation.evaluate_agents import load_agent
from evaluation.statistical_analysis import geometric_mean


def _evaluate_checkpoint(
    algorithm: str,
    checkpoint: Path,
    seed: int,
    budgets: Sequence[float],
    *,
    compiler: CompilerConfig,
    catalog: BenchmarkCatalog,
    settings: EnvironmentSettings,
    normalizer: ObservationNormalizer,
    programs,
    references: dict,
) -> list[dict[str, Any]]:
    rows = []
    for budget in budgets:
        environment = LLVMOptimizationEnv(
            compiler,
            catalog,
            settings.with_overrides({"compilation_budget_seconds": budget}),
            programs=[program.program_id for program in programs],
            artifact_root=(
                f"experiments/artifacts/model-selection/{algorithm}/"
                f"seed-{seed}/{checkpoint.stem}/budget-{budget:g}"
            ),
            normalizer=normalizer,
            seed=seed,
        )
        agent = load_agent(
            algorithm,
            checkpoint,
            environment.observation_dim,
            environment.action_space.n,
            seed,
            "configs/agents.yaml",
        )
        for program in programs:
            observation, _ = environment.reset(
                seed=seed,
                options={
                    "program_id": program.program_id,
                    "reference_metrics": references[program.program_id],
                },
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
                reference=references[program.program_id],
                metadata={
                    "checkpoint": str(checkpoint),
                    "budget_seconds": budget,
                    "inference_seconds": inference_seconds,
                    "selection_split": "validation",
                },
            )
            row["budget_seconds"] = budget
            rows.append(row)
        environment.close()
    return rows


def select_models(
    *,
    algorithms: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    output_path: str = "experiments/results/model_selection.jsonl",
) -> Path:
    with Path("configs/experiments.yaml").open("r", encoding="utf-8") as stream:
        study = yaml.safe_load(stream)["study"]
    selected_algorithms = tuple(algorithms or study["algorithms"])
    selected_seeds = tuple(seeds or study["seeds"])
    checkpoint_episodes = tuple(int(value) for value in study["training_episode_budgets"])
    budgets = tuple(float(value) for value in study["search_budgets_seconds"])
    compiler = CompilerConfig.load("configs/compiler.yaml")
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    settings = EnvironmentSettings.load_frozen_reward("configs/environment.yaml")
    normalizer = ObservationNormalizer.load(
        "experiments/normalizers/train-split.json"
    )
    programs = catalog.for_split("validation")
    reference_path = Path("experiments/results/shared_o0_references.jsonl")
    references = load_reference_metrics(reference_path) if reference_path.exists() else {}
    missing = [program for program in programs if program.program_id not in references]
    if missing:
        reference_environment = LLVMOptimizationEnv(
            compiler,
            catalog,
            settings,
            programs=[program.program_id for program in missing],
            artifact_root="experiments/artifacts/model-selection/references",
            normalizer=normalizer,
        )
        for program in missing:
            references[program.program_id] = reference_environment.runner.evaluate_reference(
                program, label="main-o0-reference"
            )
        save_reference_metrics(reference_path, references.values())

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    selection_manifest = []
    for algorithm in selected_algorithms:
        for seed in selected_seeds:
            training_checkpoint = Path("experiments/checkpoints") / (
                f"model-selection-{algorithm}-seed-{seed}.json"
            )
            summary = train_agent(
                algorithm,
                seed,
                training_episodes=max(checkpoint_episodes),
                normalizer_path="experiments/normalizers/train-split.json",
                checkpoint_path=str(training_checkpoint),
                log_path=(
                    f"experiments/logs/model-selection-"
                    f"{algorithm}-seed-{seed}.jsonl"
                ),
                transition_log_path=(
                    f"experiments/transitions/model-selection-"
                    f"{algorithm}-seed-{seed}.jsonl"
                ),
                artifact_root=(
                    f"experiments/artifacts/model-selection/train/"
                    f"{algorithm}/seed-{seed}"
                ),
                checkpoint_episodes=checkpoint_episodes,
                settings_overrides={
                    "weights": settings.weights,
                    "early_termination_bonus": settings.early_termination_bonus,
                },
            )
            candidates = []
            for value in summary["intermediate_checkpoints"]:
                checkpoint = Path(value["checkpoint"])
                rows = _evaluate_checkpoint(
                    algorithm,
                    checkpoint,
                    seed,
                    budgets,
                    compiler=compiler,
                    catalog=catalog,
                    settings=settings,
                    normalizer=normalizer,
                    programs=programs,
                    references=references,
                )
                validation_score = geometric_mean(
                    float(row["speedup"]) for row in rows
                )
                failure_rate = 1.0 - sum(
                    bool(row["correctness"]) for row in rows
                ) / len(rows)
                candidate = {
                    "algorithm": algorithm,
                    "seed": seed,
                    "episode": value["episode"],
                    "checkpoint": str(checkpoint),
                    "training_wall_seconds": value[
                        "cumulative_training_wall_seconds"
                    ],
                    "validation_geomean_speedup": validation_score,
                    "validation_failure_rate": failure_rate,
                    "validation_program_count": len(programs),
                    "budget_count": len(budgets),
                }
                candidates.append(candidate)
                for row in rows:
                    row["metadata"].update(
                        {
                            "model_selection_episode": value["episode"],
                            "training_wall_seconds": value[
                                "cumulative_training_wall_seconds"
                            ],
                        }
                    )
                    ArtifactManager.append_jsonl(output, row)
            selected = max(
                candidates,
                key=lambda item: (
                    item["validation_geomean_speedup"],
                    -item["validation_failure_rate"],
                    -item["episode"],
                ),
            )
            destination = Path("experiments/checkpoints/selected") / (
                f"{algorithm}-seed-{seed}.json"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(selected["checkpoint"], destination)
            selected["selected_checkpoint"] = str(destination)
            selected["candidate_checkpoints"] = candidates
            selection_manifest.append(selected)
    manifest_path = output.with_name("model_selection_manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "selection_split": "validation",
                "training_episode_budgets": list(checkpoint_episodes),
                "search_budgets_seconds": list(budgets),
                "selected": selection_manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithms")
    parser.add_argument("--seeds")
    parser.add_argument(
        "--output", default="experiments/results/model_selection.jsonl"
    )
    arguments = parser.parse_args()
    print(
        select_models(
            algorithms=(
                tuple(item for item in arguments.algorithms.split(",") if item)
                if arguments.algorithms
                else None
            ),
            seeds=(
                tuple(int(item) for item in arguments.seeds.split(",") if item)
                if arguments.seeds
                else None
            ),
            output_path=arguments.output,
        )
    )


if __name__ == "__main__":
    main()
