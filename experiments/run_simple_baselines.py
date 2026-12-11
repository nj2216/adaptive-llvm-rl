from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from agents.simple_baselines import ContextualBandit, RandomForestPassPredictor
from environment.artifact_manager import ArtifactManager
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv
from evaluation.common import load_reference_metrics, result_record, save_reference_metrics


def _transition_rows(seed: int, normalizer: ObservationNormalizer) -> list[dict[str, Any]]:
    rows = []
    for algorithm in ("ppo", "dqn", "double_dqn"):
        paths = (
            Path("experiments/transitions") / f"{algorithm}-seed-{seed}.jsonl",
            Path("experiments/transitions")
            / f"model-selection-{algorithm}-seed-{seed}.jsonl",
        )
        path = next((item for item in paths if item.exists()), None)
        if path is None:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            value = json.loads(line)
            raw = value.get("raw_observation")
            if not raw or value.get("action_name") == "stop":
                continue
            info = value.get("info", {})
            rows.append(
                {
                    "observation": normalizer.transform(raw),
                    "action": int(value["action_id"]),
                    "action_name": str(value["action_name"]),
                    "reward": float(value["reward"]),
                    "improves_runtime": bool(
                        info.get("runtime_improvement_from_o0", 0.0) > 0.0
                    )
                    if info.get("correctness")
                    else False,
                    "correctness": bool(info.get("correctness", False)),
                }
            )
    if not rows:
        raise ValueError(
            f"No raw transition observations exist for seed {seed}. Run revised training first."
        )
    return rows


def run_simple_baselines(
    *,
    seeds: Sequence[int] | None = None,
    budgets: Sequence[float] | None = None,
    output_path: str = "experiments/results/simple_ml.jsonl",
    splits: Sequence[str] = ("validation", "test", "external"),
) -> Path:
    with Path("configs/experiments.yaml").open("r", encoding="utf-8") as stream:
        study = yaml.safe_load(stream)["study"]
    selected_seeds = tuple(seeds or study["seeds"])
    selected_budgets = tuple(budgets or study["search_budgets_seconds"])
    compiler = CompilerConfig.load("configs/compiler.yaml")
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    base_settings = EnvironmentSettings.load_frozen_reward("configs/environment.yaml")
    normalizer = ObservationNormalizer.load(
        "experiments/normalizers/train-split.json"
    )
    programs = [
        program for program in catalog.programs if program.split in set(splits)
    ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    reference_path = output.with_name("shared_o0_references.jsonl")
    references = load_reference_metrics(reference_path) if reference_path.exists() else {}
    missing = [program for program in programs if program.program_id not in references]
    if missing:
        reference_environment = LLVMOptimizationEnv(
            compiler,
            catalog,
            base_settings,
            programs=[program.program_id for program in missing],
            artifact_root="experiments/artifacts/simple-ml/references",
            normalizer=normalizer,
        )
        for program in missing:
            references[program.program_id] = reference_environment.runner.evaluate_reference(
                program, label="main-o0-reference"
            )
        save_reference_metrics(reference_path, references.values())

    for seed in selected_seeds:
        rows = _transition_rows(seed, normalizer)
        prototype = LLVMOptimizationEnv(
            compiler,
            catalog,
            base_settings,
            programs=[programs[0].program_id],
            artifact_root=f"experiments/artifacts/simple-ml/prototype-{seed}",
            normalizer=normalizer,
            seed=seed,
        )
        forest = RandomForestPassPredictor(
            prototype.observation_dim,
            prototype.pass_action_count,
            seed=seed,
        ).fit(rows)
        bandit = ContextualBandit(
            prototype.observation_dim,
            prototype.pass_action_count,
            seed=seed,
        ).fit(rows)
        forest_path = forest.save(
            f"experiments/checkpoints/random-forest-seed-{seed}.json"
        )
        bandit_path = bandit.save(
            f"experiments/checkpoints/contextual-bandit-seed-{seed}.json"
        )
        for method, model in (("random-forest", forest), ("contextual-bandit", bandit)):
            for budget in selected_budgets:
                settings = base_settings.with_overrides(
                    {"compilation_budget_seconds": float(budget)}
                )
                environment = LLVMOptimizationEnv(
                    compiler,
                    catalog,
                    settings,
                    programs=[program.program_id for program in programs],
                    artifact_root=(
                        f"experiments/artifacts/simple-ml/{method}/"
                        f"seed-{seed}/budget-{budget:g}"
                    ),
                    normalizer=normalizer,
                    seed=seed,
                )
                for program in programs:
                    observation, _ = environment.reset(
                        seed=seed,
                        options={
                            "program_id": program.program_id,
                            "reference_metrics": references[program.program_id],
                        },
                    )
                    while True:
                        action = model.select_action(observation)
                        observation, _, terminated, truncated, _ = environment.step(action)
                        if terminated or truncated:
                            break
                    checkpoint = forest_path if method == "random-forest" else bandit_path
                    record = result_record(
                        method=method,
                        seed=seed,
                        metrics=None,
                        program=program,
                        environment=environment,
                        reference=references[program.program_id],
                        metadata={
                            "checkpoint": str(checkpoint),
                            "budget_seconds": float(budget),
                            "transition_rows": len(rows),
                        },
                    )
                    record["budget_seconds"] = float(budget)
                    ArtifactManager.append_jsonl(output, record)
                environment.close()
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds")
    parser.add_argument("--budgets")
    parser.add_argument("--output", default="experiments/results/simple_ml.jsonl")
    arguments = parser.parse_args()
    print(
        run_simple_baselines(
            seeds=(
                tuple(int(item) for item in arguments.seeds.split(",") if item)
                if arguments.seeds
                else None
            ),
            budgets=(
                tuple(float(item) for item in arguments.budgets.split(",") if item)
                if arguments.budgets
                else None
            ),
            output_path=arguments.output,
        )
    )


if __name__ == "__main__":
    main()
