from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

import yaml

from environment.artifact_manager import ArtifactManager
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv

from .dqn import DoubleDQNAgent, DQNAgent
from .ppo import PPOAgent


def load_agent_configuration(path: str | Path, algorithm: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    common = dict(values["common"])
    algorithm_values = dict(values[algorithm])
    return {**common, **algorithm_values}


def create_agent(
    algorithm: str,
    observation_size: int,
    action_size: int,
    seed: int,
    configuration: dict[str, Any],
):
    ignored = {"training_episodes"}
    settings = {key: value for key, value in configuration.items() if key not in ignored}
    if algorithm == "ppo":
        return PPOAgent(observation_size, action_size, seed=seed, **settings)
    if algorithm == "dqn":
        return DQNAgent(observation_size, action_size, seed=seed, **settings)
    if algorithm == "double_dqn":
        return DoubleDQNAgent(observation_size, action_size, seed=seed, **settings)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def train_agent(
    algorithm: str,
    seed: int,
    *,
    compiler_path: str = "configs/compiler.yaml",
    benchmarks_path: str = "configs/benchmarks.yaml",
    environment_path: str = "configs/environment.yaml",
    agents_path: str = "configs/agents.yaml",
    normalizer_path: str = "experiments/normalizers/train-split.json",
    log_path: str | None = None,
    transition_log_path: str | None = None,
    checkpoint_path: str | None = None,
    artifact_root: str | None = None,
    training_episodes: int | None = None,
    settings_overrides: dict[str, Any] | None = None,
    action_subset: tuple[str, ...] | None = None,
    training_programs: Sequence[str] | None = None,
    checkpoint_episodes: Sequence[int] | None = None,
) -> dict[str, Any]:
    compiler = CompilerConfig.load(compiler_path)
    catalog = BenchmarkCatalog(benchmarks_path)
    settings = EnvironmentSettings.load(environment_path)
    train_programs = list(
        (program.program_id for program in catalog.for_split("train"))
        if training_programs is None
        else training_programs
    )
    if not train_programs:
        raise RuntimeError("At least one training program is required")
    if algorithm not in {"ppo", "dqn", "double_dqn"}:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    normalizer = ObservationNormalizer.load(normalizer_path)
    settings = settings.with_overrides(dict(settings_overrides or {}))
    environment = LLVMOptimizationEnv(
        compiler,
        catalog,
        settings,
        programs=train_programs,
        artifact_root=artifact_root
        or f"experiments/artifacts/train/{algorithm}/seed-{seed}",
        normalizer=normalizer,
        log_path=(
            transition_log_path
            or f"experiments/transitions/{algorithm}-seed-{seed}.jsonl"
        ),
        seed=seed,
        action_subset=action_subset,
    )
    configuration = load_agent_configuration(agents_path, algorithm)
    episodes = int(
        training_episodes
        if training_episodes is not None
        else configuration["training_episodes"]
    )
    agent = create_agent(
        algorithm,
        environment.observation_dim,
        environment.action_space.n,
        seed,
        configuration,
    )
    log = Path(log_path or f"experiments/logs/{algorithm}-seed-{seed}.jsonl")
    checkpoint = Path(
        checkpoint_path or f"experiments/checkpoints/{algorithm}-seed-{seed}.json"
    )
    summary: dict[str, Any] = {
        "algorithm": algorithm,
        "seed": seed,
        "episodes": episodes,
        "episode_rewards": [],
        "training_wall_seconds": 0.0,
        "checkpoint": str(checkpoint),
        "intermediate_checkpoints": [],
    }
    started = time.perf_counter()
    for episode in range(episodes):
        program_id = train_programs[episode % len(train_programs)]
        state, _ = environment.reset(seed=seed * 1000 + episode, options={"program_id": program_id})
        total_reward = 0.0
        steps = 0
        episode_metrics: dict[str, Any] = {}
        while True:
            if algorithm == "ppo":
                action, old_log_probability, value = agent.act(state)
            else:
                action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, info = environment.step(action)
            done = terminated or truncated
            if algorithm == "ppo":
                agent.remember(
                    state,
                    action,
                    reward,
                    done,
                    old_log_probability,
                    value,
                    next_state,
                )
            else:
                agent.remember(state, action, reward, next_state, done)
                episode_metrics = agent.train_step() or episode_metrics
            state = next_state
            total_reward += reward
            steps += 1
            if done:
                break
        if algorithm == "ppo":
            episode_metrics = agent.train()
        summary["episode_rewards"].append(total_reward)
        ArtifactManager.append_jsonl(
            log,
            {
                "algorithm": algorithm,
                "seed": seed,
                "episode": episode,
                "program_id": program_id,
                "steps": steps,
                "episode_reward": total_reward,
                "actions": info["actions"],
                "best_actions": info["best_actions"],
                "best_score": info["best_score"],
                "best_runtime_seconds": info["best_runtime_seconds"],
                "best_executable_size_bytes": info["best_executable_size_bytes"],
                "training_metrics": episode_metrics,
            },
        )
        if checkpoint_episodes and (episode + 1) in set(checkpoint_episodes):
            snapshot = checkpoint.with_name(
                f"{checkpoint.stem}-episodes-{episode + 1}{checkpoint.suffix}"
            )
            agent.save(snapshot)
            summary["intermediate_checkpoints"].append(
                {
                    "episode": episode + 1,
                    "checkpoint": str(snapshot),
                    "cumulative_training_wall_seconds": time.perf_counter()
                    - started,
                }
            )
    summary["training_wall_seconds"] = time.perf_counter() - started
    agent.save(checkpoint)
    return summary
