from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

from tqdm import tqdm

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
        artifact_root=(
            f"experiments/revised/artifacts/baselines/seed-{seed}"
        ),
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


def _greedy_episode(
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
    budget = environment.settings.compilation_budget_seconds
    lookahead_seconds = 0.0
    lookahead_evaluations = 0
    lookahead_attempts = 0
    lookahead_failures = 0
    while environment.cumulative_compilation_seconds + lookahead_seconds < budget:
        candidates = []
        for action in range(environment.pass_action_count):
            branch = copy.deepcopy(environment)
            branch.episode_directory = (
                environment.episode_directory
                / f"greedy-{environment.steps + 1:03d}-{action}"
            )
            branch.episode_directory.mkdir(parents=True, exist_ok=True)
            branch.best_bitcode = branch.episode_directory / "best.bc"
            before = branch.cumulative_compilation_seconds
            before_evaluations = branch.episode_evaluations
            before_failures = branch.episode_failures
            _, _, _, _, info = branch.step(action)
            candidate_seconds = (
                branch.cumulative_compilation_seconds - before
            )
            lookahead_seconds += candidate_seconds
            lookahead_evaluations += (
                branch.episode_evaluations - before_evaluations
            )
            lookahead_attempts += 1
            lookahead_failures += (
                branch.episode_failures - before_failures
            )
            if info.get("correctness"):
                candidates.append(
                    (
                        float(info["candidate_runtime_seconds"]),
                        action,
                        branch,
                        candidate_seconds,
                        branch.episode_evaluations - before_evaluations,
                    )
                )
            if (
                environment.cumulative_compilation_seconds + lookahead_seconds
                >= budget
            ):
                break
        if not candidates:
            break
        runtime, _, selected_branch, selected_seconds, selected_evaluations = min(
            candidates, key=lambda value: (value[0], value[1])
        )
        if runtime >= environment.current_metrics.runtime_seconds * (1.0 - 1e-12):
            break
        lookahead_seconds -= selected_seconds
        lookahead_evaluations -= selected_evaluations
        lookahead_attempts -= 1
        environment = selected_branch
        if (
            selected_branch.steps >= selected_branch.settings.max_actions
            or selected_branch.cumulative_compilation_seconds
            + lookahead_seconds
            >= budget
        ):
            break
    record = result_record(
        method="greedy-pass-selection",
        seed=seed,
        metrics=None,
        program=environment.program,
        environment=environment,
        reference=reference_metrics,
    )
    record["candidate_evaluations"] += lookahead_evaluations
    record["failed_candidate_attempts"] += lookahead_failures
    record["invalid_candidate_rate"] = (
        float(record["failed_candidate_attempts"])
        / max(float(len(record["actions"]) + lookahead_attempts), 1.0)
    )
    record["search_compiler_seconds"] += lookahead_seconds
    record["search_budget_seconds"] = budget
    record["search_budget_utilization"] = (
        record["search_compiler_seconds"] / max(budget, 1e-12)
    )
    record["greedy_lookahead_compiler_seconds"] = lookahead_seconds
    return record


def _fixed_sequence_episode(
    environment: LLVMOptimizationEnv,
    program_id: str,
    sequence: Sequence[str],
    seed: int,
    reference_metrics,
) -> dict[str, Any]:
    actions = [environment.action_names.index(action) for action in sequence]
    position = 0

    def policy(env, observation):
        nonlocal position
        if position >= len(actions):
            return env.stop_action
        action = actions[position]
        position += 1
        return action

    return _run_policy_episode(
        environment,
        program_id,
        policy,
        seed,
        reference_metrics=reference_metrics,
    )


def evaluate_baselines(
    *,
    output_path: str = "experiments/results/baselines.jsonl",
    seeds: Sequence[int] = (7, 17, 29, 41, 53, 67, 79, 97, 109, 127),
    random_trials: int = 8,
    splits: Sequence[str] = ("validation", "test", "external"),
    budgets: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    normalizer_path: str = "experiments/normalizers/train-split.json",
) -> Path:
    compiler = CompilerConfig.load("configs/compiler.yaml")
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    settings = EnvironmentSettings.load("configs/environment.yaml")
    normalizer = ObservationNormalizer.load(
        normalizer_path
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

    validation_catalog = list(catalog.for_split("validation"))
    budget_bar = tqdm(budgets, desc="Baseline search budgets", unit="budget")
    for budget in budget_bar:
        budget_bar.set_postfix(budget=f"{budget:g}s")
        budget_settings = settings.with_overrides(
            {
                "compilation_budget_seconds": float(budget),
                "max_actions": 256,
            }
        )
        seed_bar = tqdm(seeds, desc=f"Baseline budget={budget:g}s", unit="seed")
        for seed in seed_bar:
            seed_bar.set_postfix(seed=seed)
            validation_sequences: list[tuple[str, ...]] = []
            for program in programs:
                rng = random.Random(seed)

                def random_policy(environment, observation):
                    return rng.randrange(environment.action_space.n)

                environment = _environment(
                    compiler,
                    catalog,
                    budget_settings,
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
                record["search_budget_seconds"] = float(budget)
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
                    if len(environment.actions_taken) >= len(action_order):
                        return environment.stop_action
                    return action_order[len(environment.actions_taken)]

                record = _run_policy_episode(
                    environment,
                    program.program_id,
                    heuristic_policy,
                    seed,
                    reference_metrics=references[program.program_id],
                )
                record["method"] = "heuristic-fixed-order"
                record["search_budget_seconds"] = float(budget)
                ArtifactManager.append_jsonl(output, record)

                greedy_environment = _environment(
                    compiler,
                    catalog,
                    budget_settings,
                    [program.program_id],
                    normalizer,
                    seed,
                    log_path=candidates,
                )
                record = _greedy_episode(
                    greedy_environment,
                    program.program_id,
                    seed,
                    references[program.program_id],
                )
                ArtifactManager.append_jsonl(output, record)

                best: dict[str, Any] | None = None
                spent = 0.0
                evaluations = 0
                failures = 0
                attempts = 0
                wall_started = time.perf_counter()
                completed_trials = 0
                trial_bar = tqdm(
                    range(random_trials),
                    desc=(
                        f"random seed={seed} "
                        f"program={program.program_id}"
                    ),
                    unit="trial",
                    leave=False,
                )
                for trial in trial_bar:
                    remaining = float(budget) - spent
                    if remaining <= 0.0:
                        break
                    trial_settings = budget_settings.with_overrides(
                        {
                            "compilation_budget_seconds": max(remaining, 0.001),
                            "max_actions": 6,
                        }
                    )
                    trial_environment = _environment(
                        compiler,
                        catalog,
                        trial_settings,
                        [program.program_id],
                        normalizer,
                        seed * 1009 + trial,
                        log_path=candidates,
                    )
                    trial_rng = random.Random(seed * 1009 + trial)

                    def fixed_budget_policy(env, observation):
                        return trial_rng.randrange(env.pass_action_count)

                    candidate = _run_policy_episode(
                        trial_environment,
                        program.program_id,
                        fixed_budget_policy,
                        seed * 1009 + trial,
                        reference_metrics=references[program.program_id],
                    )
                    evaluations += candidate["candidate_evaluations"]
                    failures += candidate.get(
                        "failed_candidate_attempts", 0
                    )
                    attempts += len(candidate["actions"])
                    spent += candidate["search_compiler_seconds"]
                    completed_trials += 1
                    candidate["method"] = "fixed-budget-random-search"
                    candidate["metadata"].update(
                        {
                            "trial": trial,
                            "trial_seed": seed * 1009 + trial,
                            "global_budget_seconds": float(budget),
                            "cumulative_search_compiler_seconds": spent,
                        }
                    )
                    candidate["search_budget_seconds"] = float(budget)
                    ArtifactManager.append_jsonl(trials_output, candidate)
                    if program.split == "validation":
                        validation_sequences.append(
                            tuple(candidate["best_actions"])
                        )
                    if (
                        best is None
                        or candidate["best_score"] > best["best_score"]
                    ):
                        best = candidate
                if best is None:
                    raise RuntimeError(
                        f"No random-search candidates for {program.program_id}"
                    )
                best["search_wall_seconds"] = (
                    time.perf_counter() - wall_started
                )
                best["search_compiler_seconds"] = spent
                best["candidate_evaluations"] = evaluations
                best["failed_candidate_attempts"] = failures
                best["invalid_candidate_rate"] = failures / max(
                    float(attempts), 1.0
                )
                best["search_budget_seconds"] = float(budget)
                best["search_budget_utilization"] = spent / max(
                    float(budget), 1e-12
                )
                best["metadata"]["trials"] = completed_trials
                ArtifactManager.append_jsonl(output, best)

            if not validation_sequences:
                validation_sequences = [
                    ("sroa", "instcombine", "simplifycfg", "gvn")
                ]
            scored_sequences = []
            for sequence in dict.fromkeys(validation_sequences):
                rows = []
                for program in validation_catalog:
                    if program.program_id not in references:
                        reference = level_runner.evaluate_baseline(
                            program,
                            "O0",
                            label="main-o0-reference",
                        )
                        references[program.program_id] = reference
                    sequence_environment = _environment(
                        compiler,
                        catalog,
                        budget_settings,
                        [program.program_id],
                        normalizer,
                        seed,
                        log_path=candidates,
                    )
                    row = _fixed_sequence_episode(
                        sequence_environment,
                        program.program_id,
                        sequence,
                        seed,
                        references[program.program_id],
                    )
                    row["method"] = "best-discovered-fixed-sequence"
                    row["metadata"] = {
                        "sequence": list(sequence),
                        "selected_on_split": "validation",
                    }
                    row["search_budget_seconds"] = float(budget)
                    rows.append(row)
                score = math.exp(
                    sum(
                        math.log(max(float(row["speedup"]), 1e-12))
                        for row in rows
                    )
                    / len(rows)
                )
                scored_sequences.append((score, sequence, rows))
            _, fixed_sequence, validation_rows = max(
                scored_sequences, key=lambda item: (item[0], item[1])
            )
            for row in validation_rows:
                row["seed"] = seed
                ArtifactManager.append_jsonl(output, row)
            for program in programs:
                if program.split == "validation":
                    continue
                sequence_environment = _environment(
                    compiler,
                    catalog,
                    budget_settings,
                    [program.program_id],
                    normalizer,
                    seed,
                    log_path=candidates,
                )
                record = _fixed_sequence_episode(
                    sequence_environment,
                    program.program_id,
                    fixed_sequence,
                    seed,
                    references[program.program_id],
                )
                record["method"] = "best-discovered-fixed-sequence"
                record["metadata"].update(
                    {
                        "sequence": list(fixed_sequence),
                        "selected_on_split": "validation",
                    }
                )
                record["search_budget_seconds"] = float(budget)
                ArtifactManager.append_jsonl(output, record)
    return output


def export_fixed_budget_random_search(
    baseline_path: str | Path,
    trials_path: str | Path,
    output_path: str | Path,
) -> Path:
    baseline_output = Path(output_path)
    baseline_output.parent.mkdir(parents=True, exist_ok=True)
    baseline_output.unlink(missing_ok=True)
    with Path(baseline_path).open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("method") == "fixed-budget-random-search":
                with baseline_output.open("a", encoding="utf-8") as destination:
                    destination.write(json.dumps(row) + "\n")
    trial_output = baseline_output.with_name("fixed_budget_random_search_trials.jsonl")
    trial_output.unlink(missing_ok=True)
    with Path(trials_path).open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("method") == "fixed-budget-random-search":
                with trial_output.open("a", encoding="utf-8") as destination:
                    destination.write(json.dumps(row) + "\n")
    return baseline_output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/results/baselines.jsonl")
    parser.add_argument(
        "--seeds",
        default="7,17,29,41,53,67,79,97,109,127",
    )
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--budgets", default="0.1,0.25,0.5,1.0")
    arguments = parser.parse_args()
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value)
    budgets = tuple(
        float(value) for value in arguments.budgets.split(",") if value
    )
    output = evaluate_baselines(
        output_path=arguments.output,
        seeds=seeds,
        random_trials=arguments.trials,
        budgets=budgets,
    )
    export_fixed_budget_random_search(
        output,
        output.with_name("random_search_trials.jsonl"),
        output.with_name("fixed_budget_random_search.jsonl"),
    )
    print(output)


if __name__ == "__main__":
    main()
