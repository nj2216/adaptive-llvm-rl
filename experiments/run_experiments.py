from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Sequence

import yaml
from tqdm import tqdm

from agents.training import train_agent
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from evaluation.evaluate_agents import evaluate_agents
from evaluation.evaluate_baselines import (
    evaluate_baselines,
    export_fixed_budget_random_search,
)
from experiments.prepare_normalization import prepare_normalizer
from experiments.select_models import select_models
from experiments.train_simple_baselines import train_simple_baseline


def read_configuration(path: str = "configs/experiments.yaml") -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def configuration_hashes() -> dict[str, str]:
    paths = (
        "configs/compiler.yaml",
        "configs/environment.yaml",
        "configs/agents.yaml",
        "configs/benchmarks.yaml",
        "configs/experiments.yaml",
    )
    return {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in paths
    }


def source_tree_hashes() -> dict[str, str]:
    roots = ("agents", "environment", "evaluation", "experiments", "llvm")
    suffixes = {".py", ".cpp", ".c", ".yaml", ".yml", ".sh"}
    values = {}
    for root in roots:
        for path in sorted(Path(root).rglob("*")):
            if path.is_file() and path.suffix in suffixes:
                values[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (
        Path("CMakeLists.txt"),
        Path("requirements.txt"),
        Path("environment.yml"),
    ):
        values[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return values


def benchmark_input_hashes() -> dict[str, str]:
    values = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path("benchmarks/programs").glob("*.c"))
    }
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    for spec in catalog.programs:
        for path in spec.sources:
            values[str(path.relative_to(Path.cwd()))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        for argument in spec.arguments:
            path = Path(argument)
            if path.is_file():
                values[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return values


def require_clean_tree() -> None:
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if status:
        raise RuntimeError(
            "Experiments require a clean Git worktree. Commit or stash changes "
            f"before running.\n{status}"
        )


def run_experiments(
    *,
    seeds: Sequence[int] | None = None,
    training_episodes: int | None = None,
    random_trials: int | None = None,
) -> Path:
    require_clean_tree()
    configuration = read_configuration()
    compiler = CompilerConfig.load("configs/compiler.yaml")
    revised_root = Path("experiments/revised")
    result_root = revised_root / "results"
    study = configuration["study"]
    selected_seeds = tuple(seeds or study["seeds"])
    trials = int(random_trials or study["random_search_trials"])
    algorithms = tuple(study["algorithms"])
    reinforcement_learning_algorithms = tuple(
        study["reinforcement_learning_algorithms"]
    )
    simple_learning_algorithms = tuple(
        study["simple_learning_algorithms"]
    )
    budgets = tuple(float(value) for value in study["search_budgets_seconds"])
    checkpoint_episodes = tuple(int(value) for value in study["checkpoint_episodes"])
    if "budgets" not in inspect.signature(evaluate_baselines).parameters:
        raise RuntimeError(
            "The baseline evaluator must accept the configured compiler-time "
            "budget matrix before the revised experiment can run"
        )
    manifest_path = result_root / "manifest.json"
    started_utc = time.time()
    started = time.perf_counter()
    for path in (
        result_root / "baselines.jsonl",
        result_root / "agents.jsonl",
    ):
        Path(path).unlink(missing_ok=True)
    for algorithm in algorithms:
        for seed in selected_seeds:
            Path(
                revised_root / "logs" / f"{algorithm}-seed-{seed}.jsonl"
            ).unlink(
                missing_ok=True
            )
            Path(
                revised_root
                / "transitions"
                / f"{algorithm}-seed-{seed}.jsonl"
            ).unlink(missing_ok=True)

    prepare_normalizer(
        compiler_path="configs/compiler.yaml",
        benchmarks_path="configs/benchmarks.yaml",
        environment_path="configs/environment.yaml",
        output_path=str(revised_root / "normalizers" / "train-split.json"),
        artifact_root=str(revised_root / "artifacts" / "normalization"),
    )
    training_summaries = []
    training_jobs = list(
        (algorithm, seed)
        for algorithm in algorithms
        for seed in selected_seeds
    )
    for algorithm, seed in tqdm(training_jobs, desc="Training jobs", unit="job"):
            tqdm.write(f"[training] Starting {algorithm} seed={seed}")
            if algorithm in reinforcement_learning_algorithms:
                summary = train_agent(
                    algorithm,
                    seed,
                    training_episodes=training_episodes,
                    checkpoint_episodes=checkpoint_episodes,
                    normalizer_path=str(
                        revised_root / "normalizers" / "train-split.json"
                    ),
                    log_path=str(
                        revised_root
                        / "logs"
                        / f"{algorithm}-seed-{seed}.jsonl"
                    ),
                    transition_log_path=str(
                        revised_root
                        / "transitions"
                        / f"{algorithm}-seed-{seed}.jsonl"
                    ),
                    checkpoint_path=str(
                        revised_root
                        / "checkpoints"
                        / f"{algorithm}-seed-{seed}.json"
                    ),
                    artifact_root=str(
                        revised_root
                        / "artifacts"
                        / "train"
                        / algorithm
                        / f"seed-{seed}"
                    ),
                )
            elif algorithm in simple_learning_algorithms:
                summary = train_simple_baseline(
                    algorithm,
                    seed,
                    training_episodes=training_episodes or 12,
                    normalizer_path=str(
                        revised_root / "normalizers" / "train-split.json"
                    ),
                    checkpoint_path=(
                        revised_root
                        / "checkpoints"
                        / f"{algorithm}-seed-{seed}.json"
                    ),
                    log_path=(
                        revised_root
                        / "logs"
                        / f"{algorithm}-seed-{seed}.jsonl"
                    ),
                    artifact_root=(
                        revised_root
                        / "artifacts"
                        / "train"
                        / algorithm
                        / f"seed-{seed}"
                    ),
                )
            else:
                raise ValueError(f"Unsupported algorithm: {algorithm}")
            training_summaries.append(summary)
    training_manifest = result_root / "training.json"
    training_manifest.parent.mkdir(parents=True, exist_ok=True)
    training_manifest.write_text(
        json.dumps(training_summaries, indent=2) + "\n",
        encoding="utf-8",
    )
    selection_path = select_models(
        training_manifest_path=str(training_manifest),
        output_path=str(result_root / "model_selection.json"),
        selected_directory=str(revised_root / "checkpoints" / "selected"),
        normalizer_path=str(
            revised_root / "normalizers" / "train-split.json"
        ),
        artifact_root=str(revised_root / "artifacts" / "model-selection"),
    )
    selected_directory = revised_root / "checkpoints" / "selected"
    for algorithm in simple_learning_algorithms:
        for seed in selected_seeds:
            shutil.copy2(
                Path(
                    revised_root
                    / "checkpoints"
                    / f"{algorithm}-seed-{seed}.json"
                ),
                selected_directory / f"{algorithm}-seed-{seed}.json",
            )
    baseline_path = evaluate_baselines(
        seeds=selected_seeds,
        random_trials=trials,
        budgets=budgets,
        output_path=str(result_root / "baselines.jsonl"),
        normalizer_path=str(
            revised_root / "normalizers" / "train-split.json"
        ),
    )
    learning_curve_path = evaluate_agents(
        algorithms=list(reinforcement_learning_algorithms),
        seeds=selected_seeds,
        checkpoint_directory=str(revised_root / "checkpoints"),
        output_path=str(result_root / "checkpoint_learning_curves.jsonl"),
        splits=tuple(study["final_splits"]),
        budgets=(1.0,),
        checkpoint_episodes=(10, 25, 50, 75, 100),
        normalizer_path=str(
            revised_root / "normalizers" / "train-split.json"
        ),
    )
    export_fixed_budget_random_search(
        baseline_path,
        result_root / "random_search_trials.jsonl",
        result_root / "fixed_budget_random_search.jsonl",
    )
    agent_path = evaluate_agents(
        algorithms=algorithms,
        seeds=selected_seeds,
        checkpoint_directory=str(revised_root / "checkpoints"),
        checkpoint_episodes=(100,),
        output_path=str(result_root / "agents.jsonl"),
        splits=tuple(study["final_splits"]),
        budgets=budgets,
        normalizer_path=str(
            revised_root / "normalizers" / "train-split.json"
        ),
    )
    cpu_model = "unknown"
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    manifest = {
        "study": study,
        "branch": subprocess.run(
            ["git", "branch", "--show-current"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "selected_seeds": list(selected_seeds),
        "seed_hierarchy": {
            "agent_initialization": "seed",
            "environment_initialization": "seed",
            "episode_reset": "seed * 1000 + episode_index",
            "random_search_trial": "seed * 1009 + trial_index",
            "program_shuffle": "seed",
        },
        "training_episodes_override": training_episodes,
        "random_search_trials": trials,
        "configuration_sha256": configuration_hashes(),
        "source_sha256": source_tree_hashes(),
        "benchmark_sha256": benchmark_input_hashes(),
        "feature_plugin_sha256": (
            hashlib.sha256(Path("build/llvm/AmoFeatures.so").read_bytes()).hexdigest()
            if Path("build/llvm/AmoFeatures.so").is_file()
            else None
        ),
        "llvm_version": subprocess.run(
            [str(compiler.llvm_path("llvm-config")), "--version"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "clang_version": subprocess.run(
            [str(compiler.llvm_path("clang")), "--version"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()[0],
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "git_revision": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "started_with_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_utc)
        ),
        "wall_seconds": time.perf_counter() - started,
        "raw_results": [
            str(baseline_path),
            str(agent_path),
            str(learning_curve_path),
            str(result_root / "fixed_budget_random_search.jsonl"),
            str(training_manifest),
            str(selection_path),
        ]
        + sorted(
            str(path)
            for path in result_root.glob("*candidates*.jsonl")
        )
        + [str(result_root / "random_search_trials.jsonl")],
        "training_summaries": training_summaries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--random-trials", type=int)
    arguments = parser.parse_args()
    seeds = (
        tuple(int(value) for value in arguments.seeds.split(",") if value)
        if arguments.seeds
        else None
    )
    manifest = run_experiments(
        seeds=seeds,
        training_episodes=arguments.episodes,
        random_trials=arguments.random_trials,
    )
    print(manifest)


if __name__ == "__main__":
    main()
