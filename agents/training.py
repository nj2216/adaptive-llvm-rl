from __future__ import annotations

import json
import random
import resource
import time
from pathlib import Path
from typing import Any, Protocol

import yaml
from tqdm import tqdm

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
    checkpoint_episodes: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    compiler = CompilerConfig.load(compiler_path)
    catalog = BenchmarkCatalog(benchmarks_path)
    settings = EnvironmentSettings.load(environment_path)
    train_programs = [program.program_id for program in catalog.for_split("train")]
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
    program_order = []
    program_rng = random.Random(seed)
    epoch_count = (episodes + len(train_programs) - 1) // len(train_programs)
    for epoch in range(epoch_count):
        epoch_programs = list(train_programs)
        program_rng.shuffle(epoch_programs)
        program_order.extend(epoch_programs)
    program_order = program_order[:episodes]

    summary: dict[str, Any] = {
        "algorithm": algorithm,
        "seed": seed,
        "episodes": episodes,
        "episode_rewards": [],
        "training_wall_seconds": 0.0,
        "training_cpu_seconds": 0.0,
        "training_peak_rss_bytes": 0,
        "seed_hierarchy": {
            "agent_initialization": seed,
            "environment_initialization": seed,
            "episode_reset": f"{seed} * 1000 + episode_index",
            "program_shuffle": seed,
        },
        "program_order": program_order,
        "checkpoint": str(checkpoint),
        "progressive_checkpoints": [],
    }
    started = time.perf_counter()
    started_cpu = resource.getrusage(resource.RUSAGE_SELF)
    episode_bar = tqdm(
        range(episodes),
        desc=f"train {algorithm} seed={seed}",
        unit="episode",
        leave=True,
    )
    for episode in episode_bar:
        program_id = program_order[episode]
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
        completed_episodes = episode + 1
        if (
            checkpoint_episodes
            and completed_episodes in checkpoint_episodes
            and completed_episodes < episodes
        ):
            progressive = checkpoint.with_name(
                f"{checkpoint.stem}-episode-{completed_episodes}"
                f"{checkpoint.suffix}"
            )
            agent.save(progressive)
            summary["progressive_checkpoints"].append(
                {
                    "episode": completed_episodes,
                    "checkpoint": str(progressive),
                }
            )
        summary["episode_rewards"].append(total_reward)
        episode_bar.set_postfix(
            program=program_id,
            reward=f"{total_reward:.4f}",
            steps=steps,
        )
        exploration_metrics = {}
        if hasattr(agent, "epsilon"):
            exploration_metrics["epsilon"] = float(agent.epsilon)
        if hasattr(agent, "steps"):
            exploration_metrics["environment_steps"] = int(agent.steps)
        if hasattr(agent, "updates"):
            exploration_metrics["update_count"] = int(agent.updates)
        if hasattr(agent, "replay"):
            exploration_metrics["replay_buffer_size"] = len(agent.replay)
        ArtifactManager.append_jsonl(
            log,
            {
                "algorithm": algorithm,
                "seed": seed,
                "episode": episode,
                "program_id": program_id,
                "program_order_index": episode,
                "steps": steps,
                "episode_reward": total_reward,
                "actions": info["actions"],
                "best_score": info["best_score"],
                "best_runtime_seconds": info["best_runtime_seconds"],
                "best_executable_size_bytes": info["best_executable_size_bytes"],
                "training_metrics": episode_metrics,
                "exploration_metrics": exploration_metrics,
            },
        )
    stopped_cpu = resource.getrusage(resource.RUSAGE_SELF)
    summary["training_wall_seconds"] = time.perf_counter() - started
    summary["training_cpu_seconds"] = (
        stopped_cpu.ru_utime - started_cpu.ru_utime
        + stopped_cpu.ru_stime - started_cpu.ru_stime
    )
    summary["training_peak_rss_bytes"] = stopped_cpu.ru_maxrss * 1024
    agent.save(checkpoint)
    summary["progressive_checkpoints"].append(
        {"episode": episodes, "checkpoint": str(checkpoint)}
    )
    return summary
