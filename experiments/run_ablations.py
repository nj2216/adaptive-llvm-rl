from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from agents.ppo import PPOAgent
from agents.training import load_agent_configuration, train_agent
from environment.artifact_manager import ArtifactManager
from environment.benchmark_catalog import BenchmarkCatalog
from environment.config import CompilerConfig
from environment.feature_processor import ObservationNormalizer
from environment.llvm_env import EnvironmentSettings, LLVMOptimizationEnv
from environment.reward_calculator import RewardWeights
from evaluation.common import result_record


def _variant_settings(base: EnvironmentSettings, value: dict[str, Any]) -> EnvironmentSettings:
    overrides = dict(value.get("settings", {}))
    if "weights" in value:
        overrides["weights"] = RewardWeights(*tuple(value["weights"]))
    return base.with_overrides(overrides)


def _fit_variant_normalizer(
    compiler: CompilerConfig,
    catalog: BenchmarkCatalog,
    settings: EnvironmentSettings,
    action_subset: tuple[str, ...] | None,
    output_path: Path,
) -> ObservationNormalizer:
    environment = LLVMOptimizationEnv(
        compiler,
        catalog,
        settings.with_overrides(
            {
                "warmup_runs": 0,
                "timed_runs": 1,
                "compilation_budget_seconds": 100.0,
            }
        ),
        programs=[
            program.program_id for program in catalog.for_split("train")
        ],
        artifact_root="experiments/revised/artifacts/ablations/normalization",
        action_subset=action_subset,
    )
    rows: list[list[float]] = []
    for program in catalog.for_split("train"):
        environment.reset(seed=0, options={"program_id": program.program_id})
        rows.append(environment.raw_observation_for_normalization())
        for action in range(environment.pass_action_count):
            environment.reset(seed=action + 1, options={"program_id": program.program_id})
            _, _, terminated, truncated, _ = environment.step(action)
            rows.append(environment.raw_observation_for_normalization())
            if terminated:
                raise RuntimeError("Normalizer sampling unexpectedly terminated")
    normalizer = ObservationNormalizer.fit(rows)
    normalizer.save(output_path)
    return normalizer


def _evaluate_variant(
    *,
    value: dict[str, Any],
    seed: int,
    checkpoint: Path,
    compiler: CompilerConfig,
    catalog: BenchmarkCatalog,
    settings: EnvironmentSettings,
    normalizer: ObservationNormalizer,
    action_subset: tuple[str, ...] | None,
    output: Path,
) -> None:
    configuration = load_agent_configuration("configs/agents.yaml", "ppo")
    configuration.pop("training_episodes", None)
    splits = {"validation"}
    programs = [program for program in catalog.programs if program.split in splits]
    environment = LLVMOptimizationEnv(
        compiler,
        catalog,
        settings,
        programs=[program.program_id for program in programs],
        artifact_root=(
            "experiments/revised/artifacts/ablations/evaluate/"
            f"{value['name']}"
        ),
        normalizer=normalizer,
        seed=seed,
        action_subset=action_subset,
    )
    agent = PPOAgent.load(
        checkpoint,
        observation_size=environment.observation_dim,
        action_size=environment.action_space.n,
        seed=seed,
        **configuration,
    )
    for program in programs:
        observation, _ = environment.reset(
            seed=seed, options={"program_id": program.program_id}
        )
        while True:
            action, _, _ = agent.act(observation, deterministic=True)
            observation, _, terminated, truncated, _ = environment.step(action)
            if terminated or truncated:
                break
        record = result_record(
            method=f"ablation:{value['name']}",
            seed=seed,
            metrics=None,
            program=program,
            environment=environment,
            reference=environment.reference_metrics,
            metadata={
                "variant": value["name"],
                "settings": dict(value.get("settings", {})),
                "weights": value.get("weights"),
                "actions": action_subset,
                "checkpoint": str(checkpoint),
                "selection_split": "validation",
            },
        )
        ArtifactManager.append_jsonl(output, record)


def run_ablations(
    config_path: str = "configs/ablations.yaml",
    output_path: str = "experiments/revised/results/ablations.jsonl",
) -> Path:
    with Path(config_path).open("r", encoding="utf-8") as stream:
        configuration = yaml.safe_load(stream)
    compiler = CompilerConfig.load("configs/compiler.yaml")
    catalog = BenchmarkCatalog("configs/benchmarks.yaml")
    base_settings = EnvironmentSettings.load("configs/environment.yaml")
    seeds = tuple(
        int(value)
        for value in configuration.get(
            "ablation_seeds", [configuration.get("ablation_seed", 97)]
        )
    )
    episodes = int(configuration["training_episodes_per_variant"])
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    for value in configuration["variants"]:
        variant = str(value["name"])
        action_subset = (
            tuple(str(item) for item in value["actions"]) + ("stop",)
            if "actions" in value
            else None
        )
        settings = _variant_settings(base_settings, value)
        normalizer_path = (
            Path("experiments/revised/normalizers")
            / f"ablation-{variant}.json"
        )
        normalizer = _fit_variant_normalizer(
            compiler, catalog, settings, action_subset, normalizer_path
        )
        for seed in seeds:
            checkpoint = Path(
                "experiments/revised/checkpoints/"
                f"ablation-{variant}-seed-{seed}.json"
            )
            log = (
                "experiments/revised/logs/"
                f"ablation-{variant}-seed-{seed}.jsonl"
            )
            transition_log = (
                "experiments/revised/transitions/"
                f"ablation-{variant}-seed-{seed}.jsonl"
            )
            Path(log).unlink(missing_ok=True)
            Path(transition_log).unlink(missing_ok=True)
            train_agent(
                "ppo",
                seed,
                training_episodes=episodes,
                normalizer_path=str(normalizer_path),
                checkpoint_path=str(checkpoint),
                log_path=log,
                artifact_root=(
                    "experiments/revised/artifacts/ablations/train/"
                    f"{variant}/seed-{seed}"
                ),
                transition_log_path=transition_log,
                settings_overrides={
                    **dict(value.get("settings", {})),
                    **(
                        {"weights": settings.weights}
                        if "weights" in value
                        else {}
                    ),
                },
                action_subset=action_subset,
            )
            _evaluate_variant(
                value=value,
                seed=seed,
                checkpoint=checkpoint,
                compiler=compiler,
                catalog=catalog,
                settings=settings,
                normalizer=normalizer,
                action_subset=action_subset,
                output=output,
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ablations.yaml")
    parser.add_argument(
        "--output", default="experiments/revised/results/ablations.jsonl"
    )
    arguments = parser.parse_args()
    print(run_ablations(arguments.config, arguments.output))


if __name__ == "__main__":
    main()
