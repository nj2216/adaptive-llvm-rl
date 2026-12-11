from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

from agents.dqn import DoubleDQNAgent, DQNAgent
from agents.ppo import PPOAgent
from agents.training import load_agent_configuration
from environment.artifact_manager import ArtifactManager
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv

from .common import (
    load_reference_metrics,
    result_record,
    save_reference_metrics,
)


def load_agent(
    algorithm: str,
    checkpoint: str | Path,
    observation_size: int,
    action_size: int,
    seed: int,
    agents_path: str,
):
    configuration = load_agent_configuration(agents_path, algorithm)
    configuration.pop("training_episodes", None)
    if algorithm == "ppo":
        return PPOAgent.load(
            checkpoint,
            observation_size=observation_size,
            action_size=action_size,
            seed=seed,
            **configuration,
        )
    if algorithm == "dqn":
        return DQNAgent.load(
            checkpoint,
            observation_size=observation_size,
            action_size=action_size,
            seed=seed,
            **configuration,
        )
    if algorithm == "double_dqn":
        return DoubleDQNAgent.load(
            checkpoint,
            observation_size=observation_size,
            action_size=action_size,
            seed=seed,
            **configuration,
        )
    raise ValueError(f"Unknown algorithm: {algorithm}")


def evaluate_agents(
    *,
    algorithms: Sequence[str],
    seeds: Sequence[int],
    output_path: str = "experiments/results/agents.jsonl",
    checkpoint_directory: str = "experiments/checkpoints",
    splits: Sequence[str] = ("validation", "test", "external"),
    budgets: Sequence[float] | None = None,
    agents_path: str = "configs/agents.yaml",
) -> Path:
    compiler = CompilerConfig.load("configs/compiler.yaml")
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    settings = EnvironmentSettings.load_frozen_reward("configs/environment.yaml")
    normalizer = ObservationNormalizer.load(
        "experiments/normalizers/train-split.json"
    )
    if budgets is None:
        with Path("configs/experiments.yaml").open("r", encoding="utf-8") as stream:
            budgets = tuple(
                float(value)
                for value in yaml.safe_load(stream)["study"][
                    "search_budgets_seconds"
                ]
            )
    selected_budgets = tuple(float(value) for value in budgets)
    programs = [
        program for program in catalog.programs if program.split in set(splits)
    ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    reference_path = output.with_name("shared_o0_references.jsonl")
    if reference_path.exists():
        references = load_reference_metrics(reference_path)
    else:
        reference_environment = LLVMOptimizationEnv(
            compiler,
            catalog,
            settings,
            programs=[program.program_id for program in programs],
            artifact_root="experiments/artifacts/evaluation/shared-references",
            normalizer=normalizer,
            seed=seeds[0],
        )
        references = {
            program.program_id: reference_environment.runner.evaluate_reference(
                program, label="main-o0-reference"
            )
            for program in programs
        }
        save_reference_metrics(reference_path, references.values())
    missing_references = [
        program.program_id for program in programs if program.program_id not in references
    ]
    if missing_references:
        raise ValueError(
            f"Shared reference file is incomplete: {', '.join(missing_references)}"
        )
    for algorithm in algorithms:
        for seed in seeds:
            checkpoint = (
                Path(checkpoint_directory) / f"{algorithm}-seed-{seed}.json"
            )
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Missing {algorithm} checkpoint for seed {seed}: {checkpoint}"
                )
            for budget in selected_budgets:
                candidate_log = Path(
                    f"experiments/results/agent_candidates-"
                    f"{algorithm}-seed-{seed}-B-{budget:g}.jsonl"
                )
                candidate_log.unlink(missing_ok=True)
                environment = LLVMOptimizationEnv(
                    compiler,
                    catalog,
                    settings.with_overrides(
                        {"compilation_budget_seconds": budget}
                    ),
                    programs=[program.program_id for program in programs],
                    artifact_root=(
                        f"experiments/artifacts/evaluation/{algorithm}/"
                        f"seed-{seed}/budget-{budget:g}"
                    ),
                    normalizer=normalizer,
                    seed=seed,
                    log_path=candidate_log,
                )
                agent = load_agent(
                    algorithm,
                    checkpoint,
                    environment.observation_dim,
                    environment.action_space.n,
                    seed,
                    agents_path,
                )
                ordered_programs = list(programs)
                random.Random(f"{algorithm}-{seed}-{budget}").shuffle(
                    ordered_programs
                )
                for program in ordered_programs:
                    observation, _ = environment.reset(
                        seed=seed,
                        options={
                            "program_id": program.program_id,
                            "reference_metrics": references[program.program_id],
                        },
                    )
                    inference_seconds = 0.0
                    started = time.perf_counter()
                    while True:
                        decision_started = time.perf_counter()
                        if algorithm == "ppo":
                            action, _, _ = agent.act(observation, deterministic=True)
                        else:
                            action = agent.select_action(observation, explore=False)
                        inference_seconds += time.perf_counter() - decision_started
                        observation, _, terminated, truncated, _ = environment.step(action)
                        if terminated or truncated:
                            break
                    record = result_record(
                        method=algorithm,
                        seed=seed,
                        metrics=None,
                        program=program,
                        environment=environment,
                        reference=environment.reference_metrics,
                        metadata={
                            "checkpoint": str(checkpoint),
                            "inference_seconds": inference_seconds,
                            "budget_seconds": budget,
                        },
                    )
                    record["budget_seconds"] = budget
                    record["evaluation_wall_seconds"] = time.perf_counter() - started
                    ArtifactManager.append_jsonl(output, record)
                environment.close()
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithms", default="ppo,dqn,double_dqn")
    parser.add_argument("--seeds", default="7,17,29,41,53,67,79,89,101,113")
    parser.add_argument(
        "--checkpoint-directory", default="experiments/checkpoints"
    )
    parser.add_argument(
        "--output", default="experiments/results/agents.jsonl"
    )
    arguments = parser.parse_args()
    algorithms = tuple(
        value for value in arguments.algorithms.split(",") if value
    )
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value)
    print(
        evaluate_agents(
            algorithms=algorithms,
            seeds=seeds,
            output_path=arguments.output,
            checkpoint_directory=arguments.checkpoint_directory,
        )
    )


if __name__ == "__main__":
    main()
