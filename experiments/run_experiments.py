from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Sequence

import yaml

from environment.benchmark_catalog import BenchmarkCatalog
from evaluation.evaluate_agents import evaluate_agents
from evaluation.evaluate_baselines import evaluate_baselines
from experiments.prepare_normalization import prepare_normalizer
from experiments.run_ablations import run_ablations
from experiments.run_family_holdouts import run_family_holdouts
from experiments.run_simple_baselines import run_simple_baselines
from experiments.select_models import select_models
from experiments.select_reward import select_reward
from experiments.validate_benchmarks import validate_benchmarks
from experiments.validate_protocol import validate_protocol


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
        "configs/ablations.yaml",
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


def machine_snapshot() -> dict:
    cpu_model = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    frequency = {}
    for policy in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*")):
        values = {}
        for name in ("scaling_cur_freq", "scaling_min_freq", "scaling_max_freq", "scaling_governor"):
            path = policy / name
            if path.exists():
                values[name] = path.read_text(encoding="utf-8").strip()
        frequency[policy.name] = values
    thermal = {}
    for path in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        value_path = path / "temp"
        type_path = path / "type"
        if value_path.exists():
            thermal[path.name] = {
                "type": type_path.read_text(encoding="utf-8").strip()
                if type_path.exists()
                else path.name,
                "temperature_millicelsius": value_path.read_text(
                    encoding="utf-8"
                ).strip(),
            }
    perf_path = shutil.which("perf")
    perf_probe = None
    hardware_counters_available = False
    if perf_path is not None:
        try:
            probe = subprocess.run(
                [perf_path, "stat", "-e", "cycles", "-x,", "true"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            hardware_counters_available = probe.returncode == 0
            perf_probe = (probe.stderr or probe.stdout).strip()
        except subprocess.TimeoutExpired:
            perf_probe = "perf probe timed out"
    paranoid_path = Path("/proc/sys/kernel/perf_event_paranoid")
    return {
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "allowed_cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else [],
        "cpufreq": frequency,
        "thermal": thermal,
        "load_average": list(os.getloadavg()),
        "perf_available": perf_path is not None,
        "hardware_counters_available": hardware_counters_available,
        "hardware_counter_probe": perf_probe,
        "perf_event_paranoid": (
            int(paranoid_path.read_text(encoding="utf-8").strip())
            if paranoid_path.exists()
            else None
        ),
    }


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
    study = configuration["study"]
    selected_seeds = tuple(seeds or study["seeds"])
    trials = int(random_trials or study["random_search_trials"])
    algorithms = tuple(study["algorithms"])
    manifest_path = Path("experiments/results/manifest.json")
    started_utc = time.time()
    started = time.perf_counter()
    machine_before = machine_snapshot()
    for path in (
        "experiments/results/baselines.jsonl",
        "experiments/results/agents.jsonl",
    ):
        Path(path).unlink(missing_ok=True)
    for algorithm in algorithms:
        for seed in selected_seeds:
            Path(f"experiments/logs/{algorithm}-seed-{seed}.jsonl").unlink(
                missing_ok=True
            )
            Path(
                f"experiments/transitions/{algorithm}-seed-{seed}.jsonl"
            ).unlink(missing_ok=True)

    prepare_normalizer(
        compiler_path="configs/compiler.yaml",
        benchmarks_path="configs/benchmarks.yaml",
        environment_path="configs/environment.yaml",
        output_path="experiments/normalizers/train-split.json",
        artifact_root="experiments/artifacts/normalization",
    )
    benchmark_validation = validate_benchmarks()
    protocol_validation = validate_protocol()
    ablation_path = run_ablations()
    selected_reward = select_reward(ablation_path=str(ablation_path))
    model_selection_path = select_models(
        algorithms=algorithms,
        seeds=selected_seeds,
    )
    simple_ml_path = run_simple_baselines(seeds=selected_seeds)
    baseline_path = evaluate_baselines(
        seeds=selected_seeds,
        random_trials=trials,
    )
    agent_path = evaluate_agents(
        algorithms=algorithms,
        seeds=selected_seeds,
        checkpoint_directory="experiments/checkpoints/selected",
    )
    family_holdout_path = run_family_holdouts(
        algorithms=algorithms,
        seeds=selected_seeds,
        training_episodes=training_episodes,
    )
    model_selection_manifest = json.loads(
        Path("experiments/results/model_selection_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    training_summaries = [
        {
            "algorithm": value["algorithm"],
            "seed": value["seed"],
            "episodes": value["episode"],
            "training_wall_seconds": value["training_wall_seconds"],
            "checkpoint": value["selected_checkpoint"],
        }
        for value in model_selection_manifest["selected"]
    ]
    manifest = {
        "study": study,
        "selected_seeds": list(selected_seeds),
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
            ["llvm-config-18", "--version"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "clang_version": subprocess.run(
            ["clang-18", "--version"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()[0],
        "platform": platform.platform(),
        "machine_before": machine_before,
        "machine_after": machine_snapshot(),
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
            *(str(path) for path in benchmark_validation),
            str(protocol_validation),
            str(ablation_path),
            str(selected_reward),
            str(model_selection_path),
            str(simple_ml_path),
            str(baseline_path),
            str(agent_path),
            str(family_holdout_path),
            "experiments/results/shared_o0_references.jsonl",
        ]
        + sorted(str(path) for path in Path("experiments/results").glob("*candidates*.jsonl"))
        + [str(Path("experiments/results/random_search_trials.jsonl"))],
        "selected_reward": str(selected_reward),
        "model_selection_manifest": "experiments/results/model_selection_manifest.json",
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
