from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

from tqdm import tqdm
from typing import Any, Sequence

from agents.dqn import DoubleDQNAgent, DQNAgent
from agents.ppo import PPOAgent
from agents.simple_baselines import LinearContextualBandit, RandomForestBaseline
from agents.training import load_agent_configuration
from environment.artifact_manager import ArtifactManager
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv

from .common import result_record


def load_agent(
    algorithm: str,
    checkpoint: str | Path,
    observation_size: int,
    action_size: int,
    seed: int,
    agents_path: str,
):
    if algorithm == "random-forest":
        return RandomForestBaseline.load(checkpoint)
    if algorithm == "contextual-bandit":
        return LinearContextualBandit.load(checkpoint)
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
    budgets: Sequence[float] = (1.0,),
    checkpoint_episodes: Sequence[int] | None = None,
    normalizer_path: str = "experiments/normalizers/train-split.json",
    agents_path: str = "configs/agents.yaml",
) -> Path:
    compiler = CompilerConfig.load("configs/compiler.yaml")
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    base_settings = EnvironmentSettings.load("configs/environment.yaml")
    normalizer = ObservationNormalizer.load(
        normalizer_path
    )
    programs = [
        program for program in catalog.programs if program.split in set(splits)
    ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    checkpoint_episode_values = tuple(checkpoint_episodes or (100,))
    for algorithm in algorithms:
        for checkpoint_episode in checkpoint_episode_values:
            for budget in budgets:
                settings = base_settings.with_overrides(
                    {
                        "compilation_budget_seconds": float(budget),
                        "max_actions": 256,
                    }
                )
                seed_bar = tqdm(
                    seeds,
                    desc=(
                        f"eval {algorithm} ckpt={checkpoint_episode} "
                        f"budget={budget:g}s"
                    ),
                    unit="seed",
                )
                for seed in seed_bar:
                    candidate_log = Path(
                        Path(output_path).parent
                        / (
                            f"agent_candidates-{algorithm}-seed-{seed}-"
                            f"checkpoint-{checkpoint_episode}-budget-{budget:g}.jsonl"
                        )
                    )
                    candidate_log.unlink(missing_ok=True)
                    environment = LLVMOptimizationEnv(
                        compiler,
                        catalog,
                        settings,
                        programs=[program.program_id for program in programs],
                        artifact_root=(
                            f"experiments/revised/artifacts/evaluation/{algorithm}/"
                            f"seed-{seed}/budget-{budget:g}/checkpoint-{checkpoint_episode}"
                        ),
                        normalizer=normalizer,
                        seed=seed,
                        log_path=candidate_log,
                    )
                    checkpoint_root = Path(checkpoint_directory)
                    if algorithm in {"ppo", "dqn", "double_dqn"}:
                        checkpoint = (
                            checkpoint_root
                            / f"{algorithm}-seed-{seed}-episode-{checkpoint_episode}.json"
                            if checkpoint_episode < 100
                            else checkpoint_root / f"{algorithm}-seed-{seed}.json"
                        )
                    else:
                        checkpoint = checkpoint_root / f"{algorithm}-seed-{seed}.json"
                    if not checkpoint.is_file():
                        raise FileNotFoundError(
                            f"Missing {algorithm} checkpoint for seed {seed}: "
                            f"{checkpoint}"
                        )
                    agent = load_agent(
                        algorithm,
                        checkpoint,
                        environment.observation_dim,
                        environment.action_space.n,
                        seed,
                        agents_path,
                    )
                    program_bar = tqdm(
                        programs,
                        desc=(
                            f"{algorithm}/seed={seed}/"
                            f"budget={budget:g}s"
                        ),
                        unit="program",
                        leave=False,
                    )
                    for program in program_bar:
                        observation, _ = environment.reset(
                            seed=seed,
                            options={"program_id": program.program_id},
                        )
                        inference_seconds = 0.0
                        evaluation_started = time.perf_counter()
                        while True:
                            decision_started = time.perf_counter()
                            if algorithm == "ppo":
                                action, _, _ = agent.act(
                                    observation, deterministic=True
                                )
                            elif algorithm in {"dqn", "double_dqn"}:
                                action = agent.select_action(
                                    observation, explore=False
                                )
                            else:
                                action = agent.select_action(
                                    observation,
                                    tuple(range(environment.action_space.n)),
                                )
                            inference_seconds += (
                                time.perf_counter() - decision_started
                            )
                            observation, _, terminated, truncated, _ = environment.step(
                                action
                            )
                            if terminated or truncated:
                                break
                        checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                        record = result_record(
                            method=algorithm,
                            seed=seed,
                            metrics=None,
                            program=program,
                            environment=environment,
                            reference=environment.reference_metrics,
                            metadata={
                                "checkpoint": str(checkpoint),
                                "checkpoint_episode": checkpoint_episode,
                                "checkpoint_sha256": checkpoint_sha256,
                                "inference_seconds": inference_seconds,
                                "search_budget_seconds": float(budget),
                            },
                        )
                        record["search_budget_seconds"] = float(budget)
                        record["checkpoint_episode"] = checkpoint_episode
                        record["checkpoint_sha256"] = checkpoint_sha256
                        record["evaluation_wall_seconds"] = (
                            time.perf_counter() - evaluation_started
                        )
                        ArtifactManager.append_jsonl(output, record)
                        program_bar.set_postfix(program=program.program_id)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithms", default="ppo,dqn,double_dqn")
    parser.add_argument("--seeds", default="7,17,29,41,53")
    parser.add_argument("--budgets", default="0.1,0.25,0.5,1.0")
    parser.add_argument("--checkpoint-episodes", default="100")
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
            budgets=tuple(
                float(value)
                for value in arguments.budgets.split(",")
                if value
            ),
            checkpoint_episodes=tuple(
                int(value)
                for value in arguments.checkpoint_episodes.split(",")
                if value
            ),
            output_path=arguments.output,
        )
    )


if __name__ == "__main__":
    main()
