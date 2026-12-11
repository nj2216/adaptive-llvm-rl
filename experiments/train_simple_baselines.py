from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from agents.simple_baselines import (
    LinearContextualBandit,
    OptimizationExample,
    RandomForestBaseline,
)
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv


SUPPORTED_METHODS = ("random-forest", "contextual-bandit")


def _create_model(
    method: str, observation_size: int, action_size: int, seed: int
):
    if method == "random-forest":
        return RandomForestBaseline(observation_size, action_size, seed=seed)
    if method == "contextual-bandit":
        return LinearContextualBandit(
            observation_size, action_size, seed=seed, exploration=0.25
        )
    raise ValueError(f"Unknown simple-learning method: {method}")


def train_simple_baseline(
    method: str,
    seed: int,
    *,
    compiler_path: str = "configs/compiler.yaml",
    benchmarks_path: str = "configs/benchmarks.yaml",
    environment_path: str = "configs/environment.yaml",
    normalizer_path: str = "experiments/normalizers/train-split.json",
    checkpoint_path: str | Path | None = None,
    log_path: str | Path | None = None,
    training_episodes: int = 24,
    search_budget_seconds: float | None = None,
    artifact_root: str | Path | None = None,
) -> dict[str, Any]:
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown simple-learning method: {method}")
    compiler = CompilerConfig.load(compiler_path)
    catalog = BenchmarkCatalog(benchmarks_path)
    settings = EnvironmentSettings.load(environment_path)
    if search_budget_seconds is not None:
        settings = settings.with_overrides(
            {"compilation_budget_seconds": search_budget_seconds}
        )
    programs = [program.program_id for program in catalog.for_split("train")]
    environment = LLVMOptimizationEnv(
        compiler,
        catalog,
        settings,
        programs=programs,
        artifact_root=(
            artifact_root
            or f"experiments/revised/artifacts/train/{method}/seed-{seed}"
        ),
        normalizer=ObservationNormalizer.load(normalizer_path),
        seed=seed,
    )
    model = _create_model(
        method, environment.observation_dim, environment.action_space.n, seed
    )
    rng = random.Random(seed)
    examples: list[OptimizationExample] = []
    checkpoint = Path(
        checkpoint_path
        or f"experiments/checkpoints/{method}-seed-{seed}.json"
    )
    log = Path(
        log_path or f"experiments/logs/{method}-seed-{seed}.jsonl"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.unlink(missing_ok=True)
    started = time.perf_counter()
    episode_rewards = []
    for episode in range(training_episodes):
        program_id = programs[episode % len(programs)]
        observation, _ = environment.reset(
            seed=seed * 1000 + episode, options={"program_id": program_id}
        )
        total_reward = 0.0
        steps = 0
        while True:
            valid_actions = tuple(range(environment.action_space.n))
            if method == "contextual-bandit":
                action = model.select_action(
                    observation, valid_actions, explore=True
                )
            else:
                action = rng.choice(valid_actions)
            previous = tuple(observation)
            observation, reward, terminated, truncated, info = environment.step(
                action
            )
            example = OptimizationExample(previous, action, float(reward))
            examples.append(example)
            if method == "contextual-bandit":
                model.update(previous, action, float(reward))
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break
        episode_rewards.append(total_reward)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "algorithm": method,
                        "seed": seed,
                        "episode": episode,
                        "program_id": program_id,
                        "steps": steps,
                        "episode_reward": total_reward,
                        "actions": info["actions"],
                        "best_score": info["best_score"],
                        "best_runtime_seconds": info["best_runtime_seconds"],
                    }
                )
                + "\n"
            )
    if method == "random-forest":
        model.fit(examples)
    model.save(checkpoint)
    return {
        "algorithm": method,
        "seed": seed,
        "episodes": training_episodes,
        "training_examples": len(examples),
        "episode_rewards": episode_rewards,
        "training_wall_seconds": time.perf_counter() - started,
        "checkpoint": str(checkpoint),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=SUPPORTED_METHODS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--budget", type=float, default=1.0)
    arguments = parser.parse_args()
    print(
        json.dumps(
            train_simple_baseline(
                arguments.method,
                arguments.seed,
                training_episodes=arguments.episodes,
                search_budget_seconds=arguments.budget,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
