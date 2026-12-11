from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

from environment.artifact_manager import ArtifactManager
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv

from .common import result_record, save_reference_metrics


def _environment(
    compiler: CompilerConfig,
    catalog: BenchmarkCatalog,
    settings: EnvironmentSettings,
    programs: Sequence[str],
    normalizer: ObservationNormalizer,
    seed: int,
    *,
    log_path: str | Path | None = None,
) -> LLVMOptimizationEnv:
    return LLVMOptimizationEnv(
        compiler,
        catalog,
        settings,
        programs=programs,
        artifact_root=f"experiments/artifacts/baselines/seed-{seed}",
        normalizer=normalizer,
        log_path=log_path,
        seed=seed,
    )


def _run_policy_episode(
    environment: LLVMOptimizationEnv,
    program_id: str,
    policy,
    seed: int,
    *,
    reference_metrics=None,
) -> dict[str, Any]:
    observation, _ = environment.reset(
        seed=seed,
        options={
            "program_id": program_id,
            "reference_metrics": reference_metrics,
        },
    )
    while True:
        action = policy(environment, observation)
        observation, _, terminated, truncated, _ = environment.step(action)
        if terminated or truncated:
            return result_record(
                method="",
                seed=seed,
                metrics=None,
                program=environment.program,
                environment=environment,
                reference=environment.reference_metrics,
            )


def _best_discovered_sequence(seed: int) -> tuple[list[str], dict[str, Any]] | None:
    candidates = []
    paths = [
        path
        for algorithm in ("ppo", "dqn", "double_dqn")
        for path in (
            Path("experiments/logs") / f"{algorithm}-seed-{seed}.jsonl",
            Path("experiments/logs")
            / f"model-selection-{algorithm}-seed-{seed}.jsonl",
        )
    ]
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            value = json.loads(line)
            if value.get("best_actions"):
                candidates.append((float(value["best_score"]), path, value))
    if not candidates:
        return None
    _, path, value = max(candidates, key=lambda item: item[0])
    return list(value["best_actions"]), {
        "training_log": str(path),
        "training_program": value["program_id"],
        "training_best_score": float(value["best_score"]),
        "training_episode": int(value["episode"]),
    }


def _run_greedy_episode(
    environment: LLVMOptimizationEnv,
    program_id: str,
    seed: int,
    reference_metrics,
) -> dict[str, Any]:
    environment.reset(
        seed=seed,
        options={
            "program_id": program_id,
            "reference_metrics": reference_metrics,
        },
    )
    assert environment.current_bitcode is not None
    assert environment.program is not None
    assert environment.episode_directory is not None
    _, correctness_reference, _ = environment.runner._compile_reference(
        environment.program, environment.episode_directory
    )
    current_bitcode = environment.current_bitcode
    current_metrics = reference_metrics
    for step in range(environment.settings.max_actions):
        candidates = []
        for action in range(environment.pass_action_count):
            if (
                environment.cumulative_compilation_seconds
                >= environment.settings.compilation_budget_seconds
            ):
                break
            candidate_path = (
                environment.episode_directory
                / f"greedy-{step + 1:03d}-{environment.action_names[action]}.bc"
            )
            result = environment.pass_executor.execute(
                current_bitcode,
                environment.action_names[action],
                candidate_path,
            )
            environment.cumulative_compilation_seconds += result.elapsed_seconds
            if not result.success:
                environment.episode_failures += 1
                continue
            metrics = environment.runner.evaluate_bitcode(
                environment.program,
                candidate_path,
                label=f"{environment.episode_id}-greedy-{step + 1:03d}-{action}",
                optimization_seconds=result.elapsed_seconds,
                reference=correctness_reference,
                metadata={
                    "episode_id": environment.episode_id,
                    "action": environment.action_names[action],
                    "greedy_step": step + 1,
                },
            )
            environment.cumulative_compilation_seconds += metrics.compilation_seconds
            environment.episode_evaluations += 1
            if not metrics.correctness:
                environment.episode_failures += 1
                continue
            candidates.append((metrics.runtime_seconds, action, candidate_path, metrics))
        if not candidates:
            break
        runtime, action, candidate_path, metrics = min(candidates, key=lambda item: item[0])
        if runtime >= current_metrics.runtime_seconds:
            break
        current_bitcode = candidate_path
        current_metrics = metrics
        environment.actions_taken.append(action)
        environment.action_counts[action] += 1
        environment.steps += 1
        environment.current_bitcode = candidate_path
        environment.current_metrics = metrics
        environment.best_metrics = metrics
        environment.best_bitcode = candidate_path
        environment.best_action_ids = tuple(environment.actions_taken)
        environment.best_step = environment.steps
        environment.best_cumulative_compilation_seconds = (
            environment.cumulative_compilation_seconds
        )
    return result_record(
        method="greedy-pass-selection",
        seed=seed,
        metrics=None,
        program=environment.program,
        environment=environment,
        reference=reference_metrics,
    )


def evaluate_baselines(
    *,
    output_path: str = "experiments/results/baselines.jsonl",
    seeds: Sequence[int] = (7, 17, 29, 41, 53, 67, 79, 89, 101, 113),
    random_trials: int = 8,
    splits: Sequence[str] = ("validation", "test", "external"),
) -> Path:
    compiler = CompilerConfig.load("configs/compiler.yaml")
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    settings = EnvironmentSettings.load_frozen_reward("configs/environment.yaml")
    normalizer = ObservationNormalizer.load(
        "experiments/normalizers/train-split.json"
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    candidates = output.with_name("baseline_candidates.jsonl")
    trials_output = output.with_name("random_search_trials.jsonl")
    candidates.unlink(missing_ok=True)
    trials_output.unlink(missing_ok=True)
    programs = [
        program for program in catalog.programs if program.split in set(splits)
    ]
    program_ids = [program.program_id for program in programs]
    with Path("configs/experiments.yaml").open("r", encoding="utf-8") as stream:
        search_budgets = tuple(
            float(value)
            for value in yaml.safe_load(stream)["study"]["search_budgets_seconds"]
        )

    level_runner_environment = _environment(
        compiler, catalog, settings, program_ids, normalizer, seeds[0]
    )
    level_runner = level_runner_environment.runner
    references = {}
    level_tasks = []
    for program in programs:
        reference_metrics = level_runner.evaluate_reference(
            program, label="main-o0-reference"
        )
        references[program.program_id] = reference_metrics
        level_tasks.extend((program, level) for level in ("O0", "O2", "O3", "Oz"))
    save_reference_metrics(
        output.with_name("shared_o0_references.jsonl"), references.values()
    )

    random.Random(seeds[0]).shuffle(level_tasks)
    for program, level in level_tasks:
        reference_metrics = references[program.program_id]
        started = time.perf_counter()
        metrics = (
            reference_metrics
            if level == "O0"
            else level_runner.evaluate_baseline(
                program, level, label=f"main-{level}"
            )
        )
        record = result_record(
                method=f"llvm-{level}",
                seed=None,
                metrics=metrics,
                program=program,
                reference=reference_metrics,
            )
        record["search_wall_seconds"] = time.perf_counter() - started
        record["metadata"]["benchmark_order_seed"] = seeds[0]
        ArtifactManager.append_jsonl(output, record)

    for seed in seeds:
        rng = random.Random(seed)

        def random_policy(environment, observation):
            return rng.randrange(environment.action_space.n)

        for program in programs:
            environment = _environment(
                compiler,
                catalog,
                settings,
                [program.program_id],
                normalizer,
                seed,
                log_path=candidates,
            )
            record = _run_policy_episode(
                environment,
                program.program_id,
                random_policy,
                seed,
                reference_metrics=references[program.program_id],
            )
            record["method"] = "random-pass-selection"
            ArtifactManager.append_jsonl(output, record)

            action_order = [
                environment.action_names.index("sroa"),
                environment.action_names.index("instcombine"),
                environment.action_names.index("simplifycfg"),
                environment.action_names.index("gvn"),
                environment.action_names.index("loop-vectorize"),
                environment.action_names.index("loop-unroll"),
            ]

            def heuristic_policy(environment, observation):
                action_index = min(
                    len(environment.actions_taken), len(action_order) - 1
                )
                return (
                    action_order[action_index]
                    if environment.steps < environment.settings.max_actions
                    else environment.stop_action
                )

            record = _run_policy_episode(
                environment,
                program.program_id,
                heuristic_policy,
                seed,
                reference_metrics=references[program.program_id],
            )
            record["method"] = "heuristic-fixed-order"
            ArtifactManager.append_jsonl(output, record)

            greedy = _run_greedy_episode(
                environment,
                program.program_id,
                seed,
                reference_metrics=references[program.program_id],
            )
            greedy["metadata"]["budget_seconds"] = (
                environment.settings.compilation_budget_seconds
            )
            ArtifactManager.append_jsonl(output, greedy)

            discovered = _best_discovered_sequence(seed)
            if discovered is not None:
                sequence, discovery_metadata = discovered

                def discovered_policy(environment, observation):
                    if len(environment.actions_taken) < len(sequence):
                        return environment.action_names.index(
                            sequence[len(environment.actions_taken)]
                        )
                    return environment.stop_action

                replay = _run_policy_episode(
                    environment,
                    program.program_id,
                    discovered_policy,
                    seed,
                    reference_metrics=references[program.program_id],
                )
                replay["method"] = "best-discovered-sequence"
                replay["metadata"].update(discovery_metadata)
                replay["metadata"]["sequence"] = sequence
                ArtifactManager.append_jsonl(output, replay)

            best: dict[str, Any] | None = None
            search_started = time.perf_counter()
            evaluations = 0
            for trial in range(random_trials):
                trial_rng = random.Random(seed * 1009 + trial)

                def fixed_budget_policy(env, observation):
                    return trial_rng.randrange(env.pass_action_count)

                candidate = _run_policy_episode(
                    environment,
                    program.program_id,
                    fixed_budget_policy,
                    seed * 1009 + trial,
                    reference_metrics=references[program.program_id],
                )
                evaluations += candidate["candidate_evaluations"]
                candidate["method"] = "fixed-budget-random-search"
                candidate["metadata"]["trial"] = trial
                ArtifactManager.append_jsonl(trials_output, candidate)
                if best is None or candidate["best_score"] > best["best_score"]:
                    best = candidate
            assert best is not None
            best["search_wall_seconds"] = time.perf_counter() - search_started
            best["candidate_evaluations"] = evaluations
            best["metadata"]["trials"] = random_trials
            ArtifactManager.append_jsonl(output, best)

            for budget in search_budgets:
                budget_environment = _environment(
                    compiler,
                    catalog,
                    settings.with_overrides(
                        {"compilation_budget_seconds": budget}
                    ),
                    [program.program_id],
                    normalizer,
                    seed,
                    log_path=candidates,
                )
                budget_rng = random.Random(seed + int(budget * 1_000_003))

                def budget_random_pass(environment, observation):
                    return budget_rng.randrange(environment.action_space.n)

                budget_random_record = _run_policy_episode(
                    budget_environment,
                    program.program_id,
                    budget_random_pass,
                    seed,
                    reference_metrics=references[program.program_id],
                )
                budget_random_record["method"] = (
                    f"random-pass-selection-B={budget:g}s"
                )
                budget_random_record["metadata"]["budget_seconds"] = budget
                ArtifactManager.append_jsonl(output, budget_random_record)

                action_order = [
                    budget_environment.action_names.index("sroa"),
                    budget_environment.action_names.index("instcombine"),
                    budget_environment.action_names.index("simplifycfg"),
                    budget_environment.action_names.index("gvn"),
                    budget_environment.action_names.index("loop-vectorize"),
                    budget_environment.action_names.index("loop-unroll"),
                ]

                def budget_heuristic(environment, observation):
                    return (
                        action_order[len(environment.actions_taken)]
                        if len(environment.actions_taken) < len(action_order)
                        else environment.stop_action
                    )

                budget_heuristic_record = _run_policy_episode(
                    budget_environment,
                    program.program_id,
                    budget_heuristic,
                    seed,
                    reference_metrics=references[program.program_id],
                )
                budget_heuristic_record["method"] = (
                    f"heuristic-fixed-order-B={budget:g}s"
                )
                budget_heuristic_record["metadata"]["budget_seconds"] = budget
                ArtifactManager.append_jsonl(output, budget_heuristic_record)

                if discovered is not None:
                    sequence, discovery_metadata = discovered

                    def budget_discovered_policy(environment, observation):
                        if len(environment.actions_taken) < len(sequence):
                            return environment.action_names.index(
                                sequence[len(environment.actions_taken)]
                            )
                        return environment.stop_action

                    budget_discovered_record = _run_policy_episode(
                        budget_environment,
                        program.program_id,
                        budget_discovered_policy,
                        seed,
                        reference_metrics=references[program.program_id],
                    )
                    budget_discovered_record["method"] = (
                        f"best-discovered-sequence-B={budget:g}s"
                    )
                    budget_discovered_record["metadata"].update(discovery_metadata)
                    budget_discovered_record["metadata"]["budget_seconds"] = budget
                    budget_discovered_record["metadata"]["sequence"] = sequence
                    ArtifactManager.append_jsonl(output, budget_discovered_record)

                budget_greedy = _run_greedy_episode(
                    budget_environment,
                    program.program_id,
                    seed,
                    reference_metrics=references[program.program_id],
                )
                budget_greedy["method"] = f"greedy-search-B={budget:g}s"
                budget_greedy["metadata"]["budget_seconds"] = budget
                ArtifactManager.append_jsonl(output, budget_greedy)

                budget_best: dict[str, Any] | None = None
                budget_evaluations = 0
                aggregate_search_seconds = 0.0
                trial = 0
                budget_started = time.perf_counter()
                while aggregate_search_seconds < budget and trial < 100:
                    remaining_budget = max(
                        budget - aggregate_search_seconds, 1e-12
                    )
                    trial_environment = _environment(
                        compiler,
                        catalog,
                        settings.with_overrides(
                            {"compilation_budget_seconds": remaining_budget}
                        ),
                        [program.program_id],
                        normalizer,
                        seed,
                        log_path=candidates,
                    )
                    trial_rng = random.Random(
                        seed * 1009 + trial + int(budget * 1_000_003)
                    )

                    def budget_random_policy(env, observation):
                        return trial_rng.randrange(env.pass_action_count)

                    candidate = _run_policy_episode(
                        trial_environment,
                        program.program_id,
                        budget_random_policy,
                        seed * 1009 + trial,
                        reference_metrics=references[program.program_id],
                    )
                    spent = float(candidate["search_wall_seconds"])
                    aggregate_search_seconds += spent
                    budget_evaluations += candidate["candidate_evaluations"]
                    candidate["method"] = f"random-search-B={budget:g}s"
                    candidate["metadata"]["budget_seconds"] = budget
                    candidate["metadata"]["trial"] = trial
                    candidate["metadata"]["aggregate_search_seconds"] = (
                        aggregate_search_seconds
                    )
                    ArtifactManager.append_jsonl(trials_output, candidate)
                    if (
                        budget_best is None
                        or candidate["speedup"] > budget_best["speedup"]
                    ):
                        budget_best = candidate
                    trial += 1
                    if spent <= 0.0:
                        break
                assert budget_best is not None
                budget_best["search_wall_seconds"] = aggregate_search_seconds
                budget_best["candidate_evaluations"] = budget_evaluations
                budget_best["metadata"]["trials"] = trial
                budget_best["metadata"]["budget_wall_seconds"] = (
                    time.perf_counter() - budget_started
                )
                ArtifactManager.append_jsonl(output, budget_best)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/results/baselines.jsonl")
    parser.add_argument("--seeds", default="7,17,29,41,53,67,79,89,101,113")
    parser.add_argument("--trials", type=int, default=8)
    arguments = parser.parse_args()
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value)
    print(evaluate_baselines(output_path=arguments.output, seeds=seeds, random_trials=arguments.trials))


if __name__ == "__main__":
    main()
