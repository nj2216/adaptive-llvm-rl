from __future__ import annotations

import argparse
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

from .common import result_record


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


def evaluate_baselines(
    *,
    output_path: str = "experiments/results/baselines.jsonl",
    seeds: Sequence[int] = (7, 17, 29, 41, 53),
    random_trials: int = 8,
    splits: Sequence[str] = ("validation", "test", "external"),
) -> Path:
    compiler = CompilerConfig.load("configs/compiler.yaml")
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    settings = EnvironmentSettings.load("configs/environment.yaml")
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

    level_runner_environment = _environment(
        compiler, catalog, settings, program_ids, normalizer, seeds[0]
    )
    level_runner = level_runner_environment.runner
    references = {}
    for program in programs:
        reference_metrics = level_runner.evaluate_baseline(
            program, "O0", label="main-o0-reference"
        )
        references[program.program_id] = reference_metrics
        for level in ("O0", "O2", "O3", "Oz"):
            started = time.perf_counter()
            metrics = level_runner.evaluate_baseline(
                program, level, label=f"main-{level}"
            )
            record = result_record(
                method=f"llvm-{level}",
                seed=None,
                metrics=metrics,
                program=program,
                reference=reference_metrics,
            )
            record["search_wall_seconds"] = time.perf_counter() - started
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
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/results/baselines.jsonl")
    parser.add_argument("--seeds", default="7,17,29,41,53")
    parser.add_argument("--trials", type=int, default=8)
    arguments = parser.parse_args()
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value)
    print(evaluate_baselines(output_path=arguments.output, seeds=seeds, random_trials=arguments.trials))


if __name__ == "__main__":
    main()
