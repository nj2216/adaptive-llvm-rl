from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Sequence

import yaml

from agents.training import train_agent
from environment.artifact_manager import ArtifactManager
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv
from evaluation.common import load_reference_metrics, result_record, save_reference_metrics
from evaluation.evaluate_agents import load_agent
from experiments.prepare_normalization import prepare_normalizer


def run_family_holdouts(
    *,
    families: Sequence[str] | None = None,
    algorithms: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    training_episodes: int | None = None,
    output_path: str = "experiments/results/family_holdouts.jsonl",
) -> Path:
    with Path("configs/experiments.yaml").open("r", encoding="utf-8") as stream:
        study = yaml.safe_load(stream)["study"]
    selected_families = tuple(families or study["family_holdout_folds"])
    selected_algorithms = tuple(algorithms or study["algorithms"])
    selected_seeds = tuple(seeds or study["seeds"])
    compiler = CompilerConfig.load("configs/compiler.yaml")
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    settings = EnvironmentSettings.load_frozen_reward("configs/environment.yaml")
    local_programs = [
        program for program in catalog.programs if program.split != "external"
    ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)

    reference_path = output.with_name("shared_o0_references.jsonl")
    references = (
        load_reference_metrics(reference_path) if reference_path.exists() else {}
    )
    for family in selected_families:
        held_out = [
            program for program in local_programs if program.workload_family == family
        ]
        training = [
            program for program in local_programs if program.workload_family != family
        ]
        if not held_out or not training:
            raise ValueError(f"Family {family} does not form a valid nonempty fold")
        normalizer_path = Path("experiments/normalizers") / f"family-{family}.json"
        prepare_normalizer(
            compiler_path="configs/compiler.yaml",
            benchmarks_path="configs/benchmarks.yaml",
            environment_path="configs/environment.yaml",
            output_path=str(normalizer_path),
            artifact_root=f"experiments/artifacts/family-holdout/{family}/normalization",
            program_ids=[program.program_id for program in training],
        )
        normalizer = ObservationNormalizer.load(normalizer_path)
        missing = [program for program in held_out if program.program_id not in references]
        if missing:
            reference_environment = LLVMOptimizationEnv(
                compiler,
                catalog,
                settings,
                programs=[program.program_id for program in missing],
                artifact_root=f"experiments/artifacts/family-holdout/{family}/references",
                normalizer=normalizer,
            )
            for program in missing:
                references[program.program_id] = (
                    reference_environment.runner.evaluate_reference(
                        program, label=f"family-{family}-o0-reference"
                    )
                )
            save_reference_metrics(reference_path, references.values())
        o2_runner_environment = LLVMOptimizationEnv(
            compiler,
            catalog,
            settings,
            programs=[program.program_id for program in held_out],
            artifact_root=f"experiments/artifacts/family-holdout/{family}/o2",
            normalizer=normalizer,
            seed=selected_seeds[0],
        )
        for program in held_out:
            o2_metrics = o2_runner_environment.runner.evaluate_baseline(
                program, "O2", label=f"family-{family}-o2"
            )
            o2_record = result_record(
                method="llvm-O2",
                seed=None,
                metrics=o2_metrics,
                program=program,
                reference=references[program.program_id],
                metadata={"heldout_workload_family": family},
            )
            ArtifactManager.append_jsonl(output, o2_record)
        o2_runner_environment.close()
        for algorithm in selected_algorithms:
            for seed in selected_seeds:
                checkpoint = Path("experiments/checkpoints") / (
                    f"family-{family}-{algorithm}-seed-{seed}.json"
                )
                train_agent(
                    algorithm,
                    seed,
                    training_programs=[program.program_id for program in training],
                    training_episodes=training_episodes,
                    normalizer_path=str(normalizer_path),
                    checkpoint_path=str(checkpoint),
                    log_path=f"experiments/logs/family-{family}-{algorithm}-seed-{seed}.jsonl",
                    transition_log_path=(
                        f"experiments/transitions/"
                        f"family-{family}-{algorithm}-seed-{seed}.jsonl"
                    ),
                    artifact_root=(
                        f"experiments/artifacts/family-holdout/{family}/"
                        f"train/{algorithm}/seed-{seed}"
                    ),
                )
                environment = LLVMOptimizationEnv(
                    compiler,
                    catalog,
                    settings,
                    programs=[program.program_id for program in held_out],
                    artifact_root=(
                        f"experiments/artifacts/family-holdout/{family}/"
                        f"evaluation/{algorithm}/seed-{seed}"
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
                for program in held_out:
                    started = time.perf_counter()
                    observation, _ = environment.reset(
                        seed=seed,
                        options={
                            "program_id": program.program_id,
                            "reference_metrics": references[program.program_id],
                        },
                    )
                    while True:
                        if algorithm == "ppo":
                            action, _, _ = agent.act(observation, deterministic=True)
                        else:
                            action = agent.select_action(observation, explore=False)
                        observation, _, terminated, truncated, _ = environment.step(action)
                        if terminated or truncated:
                            break
                    record = result_record(
                        method=algorithm,
                        seed=seed,
                        metrics=None,
                        program=program,
                        environment=environment,
                        reference=references[program.program_id],
                        metadata={
                            "heldout_workload_family": family,
                            "checkpoint": str(checkpoint),
                            "training_program_count": len(training),
                            "training_programs": [
                                item.program_id for item in training
                            ],
                        },
                    )
                    record["evaluation_wall_seconds"] = time.perf_counter() - started
                    ArtifactManager.append_jsonl(output, record)
                environment.close()
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--families")
    parser.add_argument("--algorithms")
    parser.add_argument("--seeds")
    parser.add_argument("--episodes", type=int)
    parser.add_argument(
        "--output", default="experiments/results/family_holdouts.jsonl"
    )
    arguments = parser.parse_args()
    print(
        run_family_holdouts(
            families=(
                tuple(item for item in arguments.families.split(",") if item)
                if arguments.families
                else None
            ),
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
            training_episodes=arguments.episodes,
            output_path=arguments.output,
        )
    )


if __name__ == "__main__":
    main()
