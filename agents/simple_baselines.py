from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class OptimizationExample:
    observation: tuple[float, ...]
    action: int
    reward: float


class RegressionTree:
    def __init__(
        self,
        *,
        max_depth: int,
        min_leaf_size: int,
        feature_candidates: int,
        seed: int,
    ) -> None:
        self.max_depth = max_depth
        self.min_leaf_size = min_leaf_size
        self.feature_candidates = feature_candidates
        self.random = random.Random(seed)
        self.root: dict[str, Any] | None = None

    @staticmethod
    def _mean(rows: Sequence[OptimizationExample], action_count: int) -> float:
        if not rows:
            return 0.0
        return sum(row.reward for row in rows) / len(rows)

    @staticmethod
    def _features(row: OptimizationExample, action_count: int) -> list[float]:
        return [*row.observation, float(row.action) / max(action_count - 1, 1)]

    def fit(
        self, rows: Sequence[OptimizationExample], action_count: int
    ) -> "RegressionTree":
        dimension = len(rows[0].observation) + 1 if rows else 1
        self.root = self._grow(rows, action_count, dimension, 0)
        return self

    def _grow(
        self,
        rows: Sequence[OptimizationExample],
        action_count: int,
        dimension: int,
        depth: int,
    ) -> dict[str, Any]:
        prediction = self._mean(rows, action_count)
        if (
            not rows
            or depth >= self.max_depth
            or len(rows) < 2 * self.min_leaf_size
        ):
            return {"value": prediction}

        feature_indexes = list(range(dimension))
        self.random.shuffle(feature_indexes)
        feature_indexes = feature_indexes[: self.feature_candidates]
        best: tuple[float, int, float, list[OptimizationExample], list[OptimizationExample]] | None = None
        parent_error = sum((row.reward - prediction) ** 2 for row in rows)
        for feature_index in feature_indexes:
            sorted_rows = sorted(
                rows, key=lambda row: self._features(row, action_count)[feature_index]
            )
            candidates = range(self.min_leaf_size, len(sorted_rows) - self.min_leaf_size + 1)
            for split_index in candidates:
                left = sorted_rows[:split_index]
                right = sorted_rows[split_index:]
                left_mean = self._mean(left, action_count)
                right_mean = self._mean(right, action_count)
                error = sum((row.reward - left_mean) ** 2 for row in left)
                error += sum((row.reward - right_mean) ** 2 for row in right)
                threshold = (
                    self._features(left[-1], action_count)[feature_index]
                    + self._features(right[0], action_count)[feature_index]
                ) / 2.0
                if best is None or error < best[0]:
                    best = (error, feature_index, threshold, left, right)
        if best is None or best[0] >= parent_error - 1e-15:
            return {"value": prediction}
        _, feature_index, threshold, left, right = best
        if not left or not right:
            return {"value": prediction}
        return {
            "feature": feature_index,
            "threshold": threshold,
            "left": self._grow(left, action_count, dimension, depth + 1),
            "right": self._grow(right, action_count, dimension, depth + 1),
        }

    def predict(
        self, observation: Sequence[float], action: int, action_count: int
    ) -> float:
        node = self.root
        features = [*observation, action / max(action_count - 1, 1)]
        if node is None:
            return 0.0
        while "feature" in node:
            branch = "left" if features[int(node["feature"])] <= float(node["threshold"]) else "right"
            node = node[branch]
        return float(node["value"])


class RandomForestBaseline:
    def __init__(
        self,
        observation_size: int,
        action_size: int,
        *,
        seed: int,
        tree_count: int = 24,
        max_depth: int = 5,
        min_leaf_size: int = 2,
    ) -> None:
        self.observation_size = observation_size
        self.action_size = action_size
        self.seed = seed
        self.tree_count = tree_count
        self.max_depth = max_depth
        self.min_leaf_size = min_leaf_size
        self.random = random.Random(seed)
        self.trees: list[RegressionTree] = []

    @property
    def name(self) -> str:
        return "random-forest"

    def fit(self, examples: Sequence[OptimizationExample]) -> None:
        if not examples:
            raise ValueError("Random forest requires optimization examples")
        self.trees = []
        dimension = self.observation_size + 1
        for index in range(self.tree_count):
            bootstrap = [
                examples[self.random.randrange(len(examples))]
                for _ in range(len(examples))
            ]
            self.trees.append(
                RegressionTree(
                    max_depth=self.max_depth,
                    min_leaf_size=self.min_leaf_size,
                    feature_candidates=max(1, int(math.sqrt(dimension))),
                    seed=self.seed + index * 7919,
                ).fit(bootstrap, self.action_size)
            )

    def score(self, observation: Sequence[float], action: int) -> float:
        if not self.trees:
            return 0.0
        return sum(
            tree.predict(observation, action, self.action_size)
            for tree in self.trees
        ) / len(self.trees)

    def select_action(
        self, observation: Sequence[float], valid_actions: Sequence[int]
    ) -> int:
        if not valid_actions:
            raise ValueError("No valid actions")
        return max(
            valid_actions,
            key=lambda action: (self.score(observation, action), -action),
        )

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "model": self.name,
                    "observation_size": self.observation_size,
                    "action_size": self.action_size,
                    "seed": self.seed,
                    "tree_count": self.tree_count,
                    "max_depth": self.max_depth,
                    "min_leaf_size": self.min_leaf_size,
                    "trees": [tree.root for tree in self.trees],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return output

    @classmethod
    def load(cls, path: str | Path) -> "RandomForestBaseline":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            int(values["observation_size"]),
            int(values["action_size"]),
            seed=int(values["seed"]),
            tree_count=int(values["tree_count"]),
            max_depth=int(values["max_depth"]),
            min_leaf_size=int(values["min_leaf_size"]),
        )
        for index, root in enumerate(values["trees"]):
            tree = RegressionTree(
                max_depth=model.max_depth,
                min_leaf_size=model.min_leaf_size,
                feature_candidates=1,
                seed=model.seed + index * 7919,
            )
            tree.root = root
            model.trees.append(tree)
        return model


class LinearContextualBandit:
    def __init__(
        self,
        observation_size: int,
        action_size: int,
        *,
        seed: int,
        regularization: float = 1.0,
        exploration: float = 0.25,
    ) -> None:
        if regularization <= 0.0:
            raise ValueError("regularization must be positive")
        self.observation_size = observation_size
        self.action_size = action_size
        self.seed = seed
        self.regularization = regularization
        self.exploration = exploration
        self.random = random.Random(seed)
        self.gram = [
            self._identity(observation_size + 1, regularization)
            for _ in range(action_size)
        ]
        self.inverse = [
            self._identity(observation_size + 1, 1.0 / regularization)
            for _ in range(action_size)
        ]
        self.targets = [[0.0] * (observation_size + 1) for _ in range(action_size)]

    @staticmethod
    def _identity(dimension: int, scale: float = 1.0) -> list[list[float]]:
        return [
            [scale if row == column else 0.0 for column in range(dimension)]
            for row in range(dimension)
        ]

    @staticmethod
    def _vector(observation: Sequence[float]) -> list[float]:
        return [1.0, *observation]

    def update(
        self, observation: Sequence[float], action: int, reward: float
    ) -> None:
        if action < 0 or action >= self.action_size:
            raise ValueError(f"invalid action {action}")
        vector = self._vector(observation)
        inverse_times_vector = [
            self._dot(row, vector) for row in self.inverse[action]
        ]
        denominator = 1.0 + self._dot(vector, inverse_times_vector)
        self.inverse[action] = [
            [
                self.inverse[action][row][column]
                - inverse_times_vector[row]
                * inverse_times_vector[column]
                / denominator
                for column in range(len(vector))
            ]
            for row in range(len(vector))
        ]
        for row in range(len(vector)):
            self.targets[action][row] += vector[row] * reward
            for column in range(len(vector)):
                self.gram[action][row][column] += vector[row] * vector[column]

    def fit(self, examples: Sequence[OptimizationExample]) -> None:
        for example in examples:
            self.update(example.observation, example.action, example.reward)

    @staticmethod
    def _solve(matrix: Sequence[Sequence[float]], target: Sequence[float]) -> list[float]:
        dimension = len(target)
        augmented = [
            [*matrix[row], target[row]] for row in range(dimension)
        ]
        for column in range(dimension):
            pivot = max(range(column, dimension), key=lambda row: abs(augmented[row][column]))
            if abs(augmented[pivot][column]) < 1e-12:
                augmented[column][column] += 1e-9
            augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
            divisor = augmented[column][column]
            augmented[column] = [value / divisor for value in augmented[column]]
            for row in range(dimension):
                if row == column:
                    continue
                multiplier = augmented[row][column]
                if multiplier:
                    augmented[row] = [
                        value - multiplier * pivot_value
                        for value, pivot_value in zip(
                            augmented[row], augmented[column]
                        )
                    ]
        return [augmented[row][-1] for row in range(dimension)]

    @staticmethod
    def _dot(left: Sequence[float], right: Sequence[float]) -> float:
        return sum(a * b for a, b in zip(left, right))

    def score(
        self, observation: Sequence[float], action: int, *, explore: bool = False
    ) -> float:
        vector = self._vector(observation)
        inverse_times_vector = [
            self._dot(row, vector) for row in self.inverse[action]
        ]
        weight = [
            self._dot(row, self.targets[action]) for row in self.inverse[action]
        ]
        estimate = self._dot(weight, vector)
        if not explore:
            return estimate
        uncertainty = self._dot(vector, inverse_times_vector)
        return estimate + self.exploration * math.sqrt(max(0.0, uncertainty))

    def select_action(
        self,
        observation: Sequence[float],
        valid_actions: Sequence[int],
        *,
        explore: bool = False,
    ) -> int:
        if not valid_actions:
            raise ValueError("No valid actions")
        return max(
            valid_actions,
            key=lambda action: (self.score(observation, action, explore=explore), -action),
        )

    @property
    def name(self) -> str:
        return "contextual-bandit"

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "model": self.name,
                    "observation_size": self.observation_size,
                    "action_size": self.action_size,
                    "seed": self.seed,
                    "regularization": self.regularization,
                    "exploration": self.exploration,
                    "gram": self.gram,
                    "inverse": self.inverse,
                    "targets": self.targets,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return output

    @classmethod
    def load(cls, path: str | Path) -> "LinearContextualBandit":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            int(values["observation_size"]),
            int(values["action_size"]),
            seed=int(values["seed"]),
            regularization=float(values["regularization"]),
            exploration=float(values["exploration"]),
        )
        model.gram = values["gram"]
        model.inverse = values.get("inverse", model.inverse)
        model.targets = values["targets"]
        return model
