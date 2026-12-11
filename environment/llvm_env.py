from __future__ import annotations

import json
import math
import random
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .artifact_manager import ArtifactManager
from .benchmark_catalog import BenchmarkCatalog, BenchmarkSpec
from .benchmark_runner import BenchmarkRunner, CandidateMetrics, RunOutcome
from .config import CompilerConfig
from .feature_extractor import FeatureExtractor, IR_FEATURE_NAMES
from .feature_processor import ObservationNormalizer
from .pass_executor import PassExecutor
from .reward_calculator import RewardCalculator, RewardWeights
from .spaces import Box, Discrete, GymEnv, encode_observation


@dataclass(frozen=True)
class EnvironmentSettings:
    max_actions: int
    compilation_budget_seconds: float
    invalid_action_penalty: float
    timeout_penalty: float
    incorrect_candidate_penalty: float
    early_termination_bonus: float
    use_dynamic_features: bool
    use_pass_history: bool
    warmup_runs: int
    timed_runs: int
    timeout_seconds: float
    pin_cpu: int | str | None
    weights: RewardWeights

    @classmethod
    def load(cls, path: str | Path) -> "EnvironmentSettings":
        with Path(path).open("r", encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
        env = values["environment"]
        reward = values["reward"]
        measurement = values["measurement"]
        return cls(
            max_actions=int(env["max_actions"]),
            compilation_budget_seconds=float(env["compilation_budget_seconds"]),
            invalid_action_penalty=float(env["invalid_action_penalty"]),
            timeout_penalty=float(env["timeout_penalty"]),
            incorrect_candidate_penalty=float(env["incorrect_candidate_penalty"]),
            early_termination_bonus=float(
                env.get("early_termination_bonus", 0.0)
            ),
            use_dynamic_features=bool(env["use_dynamic_features"]),
            use_pass_history=bool(env["use_pass_history"]),
            warmup_runs=int(measurement["warmup_runs"]),
            timed_runs=int(measurement["timed_runs"]),
            timeout_seconds=float(measurement["timeout_seconds"]),
            pin_cpu=measurement.get("pin_cpu"),
            weights=RewardWeights(
                runtime=float(reward["runtime_weight"]),
                size=float(reward["size_weight"]),
                compilation=float(reward["compilation_weight"]),
            ),
        )

    @classmethod
    def load_frozen_reward(
        cls,
        path: str | Path = "configs/environment.yaml",
        selection_path: str | Path = "experiments/results/selected_reward.json",
    ) -> "EnvironmentSettings":
        settings = cls.load(path)
        selected_path = Path(selection_path)
        if not selected_path.is_file():
            return settings
        value = json.loads(selected_path.read_text(encoding="utf-8"))
        definition = value["selected"]["definition"]
        overrides: dict[str, Any] = dict(definition.get("settings", {}))
        if "weights" in definition:
            overrides["weights"] = RewardWeights(
                *(float(item) for item in definition["weights"])
            )
        return settings.with_overrides(overrides)

    def with_overrides(self, overrides: Mapping[str, Any]) -> "EnvironmentSettings":
        values = {
            "max_actions": self.max_actions,
            "compilation_budget_seconds": self.compilation_budget_seconds,
            "invalid_action_penalty": self.invalid_action_penalty,
            "timeout_penalty": self.timeout_penalty,
            "incorrect_candidate_penalty": self.incorrect_candidate_penalty,
            "early_termination_bonus": self.early_termination_bonus,
            "use_dynamic_features": self.use_dynamic_features,
            "use_pass_history": self.use_pass_history,
            "warmup_runs": self.warmup_runs,
            "timed_runs": self.timed_runs,
            "timeout_seconds": self.timeout_seconds,
            "pin_cpu": self.pin_cpu,
            "weights": self.weights,
        }
        values.update(overrides)
        return EnvironmentSettings(**values)


class LLVMOptimizationEnv(GymEnv):
    metadata = {"render_modes": []}

    def __init__(
        self,
        compiler_config: CompilerConfig,
        benchmark_catalog: BenchmarkCatalog,
        settings: EnvironmentSettings,
        *,
        programs: Sequence[str] | None = None,
        artifact_root: str | Path = "experiments/artifacts",
        normalizer: ObservationNormalizer | None = None,
        log_path: str | Path | None = None,
        seed: int | None = None,
        action_subset: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.compiler = compiler_config
        self.catalog = benchmark_catalog
        self.settings = settings
        self.program_ids = tuple(programs or (program.program_id for program in self.catalog.programs))
        if not self.program_ids:
            raise ValueError("The environment requires at least one program")
        for program_id in self.program_ids:
            self.catalog.get(program_id)
        configured_action_names = tuple(
            str(action["name"]) for action in self.compiler.actions
        )
        if action_subset is None:
            self.action_names = configured_action_names
        else:
            requested = tuple(action_subset)
            unknown = [
                action
                for action in requested
                if action not in configured_action_names
            ]
            if unknown:
                raise ValueError(f"Unknown action(s): {unknown}")
            self.action_names = tuple(
                action
                for action in configured_action_names
                if action in requested and action != "stop"
            ) + ("stop",)
        self.stop_action = self.action_names.index("stop")
        self.pass_action_count = len(self.action_names) - 1
        self.feature_dim = len(IR_FEATURE_NAMES)
        self.observation_dim = (
            2 * self.feature_dim
            + self.pass_action_count
            + len(self.action_names)
            + 10
        )
        self.normalizer = normalizer or ObservationNormalizer.identity(self.observation_dim)
        self.action_space = Discrete(len(self.action_names), seed=seed)
        self.observation_space = Box(
            low=-100.0, high=100.0, shape=(self.observation_dim,), dtype="float32"
        )
        self.random = random.Random(seed)
        self.artifacts = ArtifactManager.create(artifact_root)
        self.log_path = Path(log_path) if log_path else None
        self.feature_extractor = FeatureExtractor(compiler_config)
        self.pass_executor = PassExecutor(compiler_config)
        self.runner = BenchmarkRunner(
            compiler_config,
            output_root=self.artifacts.root / "measurements",
            warmup_runs=settings.warmup_runs,
            timed_runs=settings.timed_runs,
            timeout_seconds=settings.timeout_seconds,
            pin_cpu=settings.pin_cpu,
        )
        self.reward = RewardCalculator(
            settings.weights, settings.compilation_budget_seconds
        )
        self._reset_episode_state()

    @property
    def raw_observation_dimension(self) -> int:
        return self.observation_dim

    def _reset_episode_state(self) -> None:
        self.current_bitcode: Path | None = None
        self.current_metrics: CandidateMetrics | None = None
        self.reference_metrics: CandidateMetrics | None = None
        self.initial_raw_features: tuple[float, ...] = tuple(
            0.0 for _ in range(self.feature_dim)
        )
        self.previous_raw_features: tuple[float, ...] = self.initial_raw_features
        self.raw_features: tuple[float, ...] = self.initial_raw_features
        self.actions_taken: list[int] = []
        self.action_counts = [0 for _ in range(self.pass_action_count)]
        self.steps = 0
        self.cumulative_compilation_seconds = 0.0
        self.cumulative_pass_seconds = 0.0
        self.episode_directory: Path | None = None
        self.best_bitcode: Path | None = None
        self.best_metrics: CandidateMetrics | None = None
        self.best_score = -math.inf
        self.best_action_ids: tuple[int, ...] = ()
        self.best_step = 0
        self.best_cumulative_compilation_seconds = 0.0
        self.program: BenchmarkSpec | None = None
        self.episode_id = ""
        self.episode_evaluations = 0
        self.episode_failures = 0
        self.last_pass_changed = 0.0
        self.last_pass_success = 0.0
        self.last_pass_cost_fraction = 0.0
        self.last_candidate_success = 0.0
        self.last_optimization_remark_fraction = 0.0
        self.transition_observation: list[float] = []

    def seed(self, seed: int | None = None) -> list[int | None]:
        self.random.seed(seed)
        if hasattr(self.action_space, "seed"):
            self.action_space.seed(seed)
        return [seed]

    def _cycle_program(self, program_id: str | None) -> BenchmarkSpec:
        selected = program_id or self.random.choice(self.program_ids)
        return self.catalog.get(selected)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[list[float], dict[str, Any]]:
        super().reset(seed=seed) if hasattr(super(), "reset") else None
        if seed is not None:
            self.random.seed(seed)
        self._reset_episode_state()
        requested_program = (options or {}).get("program_id")
        self.program = self._cycle_program(requested_program)
        self.episode_id = f"{self.program.program_id}-{uuid.uuid4().hex[:10]}"
        self.episode_directory = self.artifacts.episode_directory(self.episode_id)
        input_path = self.episode_directory / "step-000-input.bc"
        input_path, _, _ = self.runner.compile_source_to_bitcode(self.program, input_path)
        self.current_bitcode = input_path
        supplied_reference = (options or {}).get("reference_metrics")
        if supplied_reference is not None and not isinstance(
            supplied_reference, CandidateMetrics
        ):
            raise TypeError("reference_metrics must be a CandidateMetrics instance")
        if supplied_reference is None:
            reference_path = self.episode_directory / "reference.bc"
            reference_path, _, _ = self.runner.compile_source_to_bitcode(
                self.program, reference_path
            )
            self.reference_metrics = self.runner.evaluate_bitcode(
                self.program,
                reference_path,
                label=f"{self.episode_id}-reference",
                metadata={
                    "role": "episode-reference",
                    "episode_id": self.episode_id,
                },
            )
        else:
            self.reference_metrics = supplied_reference
        self.current_metrics = self.reference_metrics
        if not self.reference_metrics.correctness:
            raise RuntimeError(f"Invalid reference candidate for {self.program.program_id}")
        self.raw_features = tuple(
            self.feature_extractor.vector(
                input_path,
                )
        )
        self.initial_raw_features = self.raw_features
        self.previous_raw_features = self.raw_features
        self.best_metrics = self.reference_metrics
        self.best_score = self.settings.weights.scalar_quality(
            self.reference_metrics,
            self.reference_metrics,
            0.0,
            self.settings.compilation_budget_seconds,
        )
        self.best_bitcode = self.episode_directory / "best.bc"
        shutil.copy2(input_path, self.best_bitcode)
        return self._observation(), self._info()

    def _raw_observation(self) -> list[float]:
        features = (
            list(self.raw_features)
            if self.settings.use_dynamic_features
            else list(self.initial_raw_features)
        )
        deltas = [
            value - previous
            for value, previous in zip(self.raw_features, self.previous_raw_features)
        ]
        if not self.settings.use_dynamic_features:
            deltas = [0.0 for _ in deltas]
        history = (
            [float(value) for value in self.action_counts]
            if self.settings.use_pass_history
            else [0.0 for _ in self.action_counts]
        )
        previous_action = [0.0 for _ in self.action_names]
        if self.settings.use_pass_history and self.actions_taken:
            previous_action[self.actions_taken[-1]] = 1.0
        step_fraction = self.steps / max(self.settings.max_actions, 1)
        compile_fraction = min(
            self.cumulative_compilation_seconds
            / max(self.settings.compilation_budget_seconds, 1e-12),
            1.0,
        )
        return (
            features
            + deltas
            + history
            + previous_action
            + [
                step_fraction,
                compile_fraction,
                1.0 - compile_fraction,
                self.episode_evaluations / max(self.settings.max_actions, 1),
                self.episode_failures
                / max(self.episode_failures + self.episode_evaluations, 1),
                self.last_pass_changed,
                self.last_pass_success,
                self.last_pass_cost_fraction,
                self.last_candidate_success,
                self.last_optimization_remark_fraction,
            ]
        )

    def _observation(self):
        if len(self.normalizer.mean) != self.observation_dim:
            raise ValueError(
                "Normalizer dimension does not match the configured environment observation"
            )
        return encode_observation(
            self.normalizer.transform(self._raw_observation())
        )

    def _info(self) -> dict[str, Any]:
        metrics = self.best_metrics
        return {
            "episode_id": self.episode_id,
            "program_id": self.program.program_id if self.program else None,
            "step": self.steps,
            "actions": [self.action_names[action] for action in self.actions_taken],
            "cumulative_compilation_seconds": self.cumulative_compilation_seconds,
            "best_bitcode": str(self.best_bitcode) if self.best_bitcode else None,
            "best_score": self.best_score,
            "best_step": self.best_step,
            "best_actions": [
                self.action_names[action] for action in self.best_action_ids
            ],
            "best_cumulative_compilation_seconds": (
                self.best_cumulative_compilation_seconds
            ),
            "best_runtime_seconds": metrics.runtime_seconds if metrics else None,
            "best_executable_size_bytes": metrics.executable_size_bytes if metrics else None,
            "evaluations": self.episode_evaluations,
            "failures": self.episode_failures,
        }

    def step(
        self, action: int
    ) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        if self.current_bitcode is None or self.current_metrics is None:
            raise RuntimeError("reset() must be called before step()")
        if not self.action_space.contains(int(action)):
            raise ValueError(
                f"Action {action} is outside the configured discrete action space"
            )

        action = int(action)
        self.transition_observation = self._raw_observation()
        if action == self.stop_action:
            remaining_steps = max(
                self.settings.max_actions - self.steps, 0
            ) / max(self.settings.max_actions, 1)
            reward = self.settings.early_termination_bonus * remaining_steps
            info = {
                **self._info(),
                "stopped": True,
                "early_termination_bonus": reward,
            }
            self._append_transition(action, reward, True, False, info)
            return self._observation(), reward, True, False, info

        previous_metrics = self.current_metrics
        output = (
            self.episode_directory
            / f"step-{self.steps + 1:03d}-{self.action_names[action]}.bc"
            if self.episode_directory
            else self.artifacts.root / f"{uuid.uuid4().hex}.bc"
        )
        self.actions_taken.append(action)
        self.action_counts[action] += 1
        self.steps += 1
        result = self.pass_executor.execute(
            self.current_bitcode,
            self.action_names[action],
            output,
            metadata_path=output.with_suffix(".pass.json"),
        )
        self.cumulative_pass_seconds += result.elapsed_seconds
        self.cumulative_compilation_seconds += result.elapsed_seconds
        self.last_pass_changed = float(result.changed is True)
        self.last_pass_success = float(result.success)
        self.last_pass_cost_fraction = min(
            result.elapsed_seconds
            / max(self.settings.compilation_budget_seconds, 1e-12),
            1.0,
        )
        self.last_candidate_success = 0.0
        self.last_optimization_remark_fraction = min(
            result.optimization_remark_count / 100.0, 1.0
        )
        if not result.success:
            self.episode_failures += 1
            self.current_bitcode = self.current_bitcode
            penalty = (
                self.settings.timeout_penalty
                if "timed out" in (result.error or "")
                else self.settings.invalid_action_penalty
            )
            return self._finalize_failure(
                self.reward.failure_penalty(penalty, result.elapsed_seconds),
                result.as_dict(),
            )

        metrics = self.runner.evaluate_bitcode(
            self.program,
            output,
            label=f"{self.episode_id}-step-{self.steps:03d}",
            optimization_seconds=result.elapsed_seconds,
            reference=self.reference_metrics,
            metadata={
                "episode_id": self.episode_id,
                "action": self.action_names[action],
                "step": self.steps,
            },
        )
        self.episode_evaluations += 1
        incremental_seconds = result.elapsed_seconds + metrics.compilation_seconds
        self.cumulative_compilation_seconds += metrics.compilation_seconds
        if not metrics.correctness:
            self.last_candidate_success = 0.0
            self.episode_failures += 1
            return self._finalize_failure(
                self.reward.failure_penalty(
                    self.settings.incorrect_candidate_penalty,
                    incremental_seconds,
                ),
                metrics.as_dict(),
            )

        self.last_candidate_success = 1.0
        self.previous_raw_features = self.raw_features
        self.raw_features = tuple(self.feature_extractor.vector(output))
        self.current_bitcode = output
        self.current_metrics = metrics
        reward = self.reward.incremental(
            self.reference_metrics,
            previous_metrics,
            metrics,
            incremental_seconds,
        )
        score = self.settings.weights.scalar_quality(
            metrics,
            self.reference_metrics,
            self.cumulative_compilation_seconds,
            self.settings.compilation_budget_seconds,
        )
        if score > self.best_score:
            self.best_score = score
            self.best_metrics = metrics
            self.best_action_ids = tuple(self.actions_taken)
            self.best_step = self.steps
            self.best_cumulative_compilation_seconds = (
                self.cumulative_compilation_seconds
            )
            self.best_bitcode = self.episode_directory / "best.bc"
            shutil.copy2(output, self.best_bitcode)

        terminated = False
        truncated = (
            self.steps >= self.settings.max_actions
            or self.cumulative_compilation_seconds
            >= self.settings.compilation_budget_seconds
        )
        info = {
            **self._info(),
            "candidate_runtime_seconds": metrics.runtime_seconds,
            "candidate_executable_size_bytes": metrics.executable_size_bytes,
            "candidate_compilation_seconds": metrics.compilation_seconds,
            "candidate_optimization_seconds": metrics.optimization_seconds,
            "runtime_improvement_from_o0": self.reward.runtime_improvement(
                self.reference_metrics, metrics
            ),
            "search_compile_cost_seconds": self.cumulative_compilation_seconds,
            "final_program_compilation_seconds": metrics.compilation_seconds,
            "remaining_compilation_budget_seconds": max(
                self.settings.compilation_budget_seconds
                - self.cumulative_compilation_seconds,
                0.0,
            ),
            "candidate_bitcode": str(output),
            "cumulative_pass_seconds": self.cumulative_pass_seconds,
            "cumulative_compilation_seconds": (
                self.cumulative_compilation_seconds
            ),
            "incremental_reward": reward,
            "changed_ir": result.changed,
            "verifier_success": result.verifier_success,
            "correctness": True,
        }
        self._append_transition(action, reward, terminated, truncated, info)
        return self._observation(), reward, terminated, truncated, info

    def _finalize_failure(
        self, penalty: float, failure: dict[str, Any]
    ) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        truncated = (
            self.steps >= self.settings.max_actions
            or self.cumulative_compilation_seconds
            >= self.settings.compilation_budget_seconds
        )
        info = {
            **self._info(),
            "candidate_failure": failure,
            "correctness": False,
            "rolled_back": True,
        }
        self.previous_raw_features = self.raw_features
        self._append_transition(
            self.actions_taken[-1], penalty, False, truncated, info
        )
        return self._observation(), penalty, False, truncated, info

    def _append_transition(
        self,
        action: int,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
    ) -> None:
        if self.log_path is None:
            return
        self.artifacts.append_jsonl(
            self.log_path,
            {
                "episode_id": self.episode_id,
                "program_id": self.program.program_id if self.program else None,
                "step": self.steps,
                "action_id": action,
                "action_name": self.action_names[action],
                "raw_observation": self.transition_observation,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "info": info,
            },
        )

    def raw_observation_for_normalization(self) -> list[float]:
        return self._raw_observation()
