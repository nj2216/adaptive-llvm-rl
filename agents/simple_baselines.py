from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


def one_hot(action: int, action_count: int) -> list[float]:
    values = [0.0 for _ in range(action_count)]
    if 0 <= action < action_count:
        values[action] = 1.0
    return values


@dataclass
class TreeNode:
    probability: float
    feature: int | None = None
    threshold: float | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None

    def predict(self, values: Sequence[float]) -> float:
        if self.feature is None or self.threshold is None:
            return self.probability
        child = self.left if values[self.feature] <= self.threshold else self.right
        return self.probability if child is None else child.predict(values)

    def as_dict(self) -> dict[str, Any]:
        value = {"probability": self.probability}
        if self.feature is not None:
            value.update(
                {
                    "feature": self.feature,
                    "threshold": self.threshold,
                    "left": self.left.as_dict() if self.left else None,
                    "right": self.right.as_dict() if self.right else None,
                }
            )
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TreeNode":
        return cls(
            probability=float(value["probability"]),
            feature=(int(value["feature"]) if "feature" in value else None),
            threshold=(
                float(value["threshold"]) if "threshold" in value else None
            ),
            left=(cls.from_dict(value["left"]) if value.get("left") else None),
            right=(cls.from_dict(value["right"]) if value.get("right") else None),
        )


class RandomForestPassPredictor:
    def __init__(
        self,
        observation_size: int,
        action_count: int,
        *,
        seed: int,
        trees: int = 32,
        maximum_depth: int = 7,
        minimum_leaf_size: int = 3,
    ) -> None:
        self.observation_size = observation_size
        self.action_count = action_count
        self.seed = seed
        self.tree_count = trees
        self.maximum_depth = maximum_depth
        self.minimum_leaf_size = minimum_leaf_size
        self.roots: list[TreeNode] = []

    @staticmethod
    def _gini(labels: Sequence[int]) -> float:
        if not labels:
            return 0.0
        probability = sum(labels) / len(labels)
        return 2.0 * probability * (1.0 - probability)

    def _fit_node(
        self,
        features: list[list[float]],
        labels: list[int],
        depth: int,
        rng: random.Random,
    ) -> TreeNode:
        probability = sum(labels) / len(labels)
        if (
            depth >= self.maximum_depth
            or len(labels) < 2 * self.minimum_leaf_size
            or probability in (0.0, 1.0)
        ):
            return TreeNode(probability)
        feature_count = max(1, int(math.sqrt(len(features[0]))))
        feature_pool = rng.sample(
            range(len(features[0])), min(feature_count, len(features[0]))
        )
        parent_impurity = self._gini(labels)
        best: tuple[float, int, float, list[int], list[int]] | None = None
        for feature in feature_pool:
            ordered = sorted(set(row[feature] for row in features))
            if len(ordered) < 2:
                continue
            threshold_candidates = [
                ordered[max(0, min(len(ordered) - 2, index))]
                for index in sorted(
                    set(
                        round(fraction * (len(ordered) - 2))
                        for fraction in (0.1, 0.25, 0.5, 0.75, 0.9)
                    )
                )
            ]
            for threshold in threshold_candidates:
                left = [
                    index for index, row in enumerate(features)
                    if row[feature] <= threshold
                ]
                right = [
                    index for index, row in enumerate(features)
                    if row[feature] > threshold
                ]
                if len(left) < self.minimum_leaf_size or len(right) < self.minimum_leaf_size:
                    continue
                impurity = (
                    len(left) * self._gini([labels[index] for index in left])
                    + len(right) * self._gini([labels[index] for index in right])
                ) / len(labels)
                gain = parent_impurity - impurity
                if best is None or gain > best[0]:
                    best = (gain, feature, threshold, left, right)
        if best is None or best[0] <= 0.0:
            return TreeNode(probability)
        _, feature, threshold, left_indices, right_indices = best
        return TreeNode(
            probability=probability,
            feature=feature,
            threshold=threshold,
            left=self._fit_node(
                [features[index] for index in left_indices],
                [labels[index] for index in left_indices],
                depth + 1,
                rng,
            ),
            right=self._fit_node(
                [features[index] for index in right_indices],
                [labels[index] for index in right_indices],
                depth + 1,
                rng,
            ),
        )

    def fit(self, rows: Sequence[dict[str, Any]]) -> "RandomForestPassPredictor":
        samples = [
            list(row["observation"]) + one_hot(int(row["action"]), self.action_count)
            for row in rows
        ]
        labels = [int(bool(row["improves_runtime"])) for row in rows]
        if not samples or len(samples) != len(labels):
            raise ValueError("Random forest requires nonempty aligned samples")
        rng = random.Random(self.seed)
        self.roots = []
        for _ in range(self.tree_count):
            indices = [rng.randrange(len(samples)) for _ in samples]
            self.roots.append(
                self._fit_node(
                    [samples[index] for index in indices],
                    [labels[index] for index in indices],
                    0,
                    rng,
                )
            )
        return self

    def improvement_probability(
        self, observation: Sequence[float], action: int
    ) -> float:
        values = list(observation) + one_hot(action, self.action_count)
        if not self.roots:
            raise RuntimeError("Random forest has not been trained")
        return sum(root.predict(values) for root in self.roots) / len(self.roots)

    def select_action(self, observation: Sequence[float]) -> int:
        return max(
            range(self.action_count),
            key=lambda action: self.improvement_probability(observation, action),
        )

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "model": "random_forest",
                    "observation_size": self.observation_size,
                    "action_count": self.action_count,
                    "seed": self.seed,
                    "trees": self.tree_count,
                    "maximum_depth": self.maximum_depth,
                    "minimum_leaf_size": self.minimum_leaf_size,
                    "roots": [root.as_dict() for root in self.roots],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return output

    @classmethod
    def load(cls, path: str | Path) -> "RandomForestPassPredictor":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            int(value["observation_size"]),
            int(value["action_count"]),
            seed=int(value["seed"]),
            trees=int(value["trees"]),
            maximum_depth=int(value["maximum_depth"]),
            minimum_leaf_size=int(value["minimum_leaf_size"]),
        )
        model.roots = [TreeNode.from_dict(root) for root in value["roots"]]
        return model


class ContextualBandit:
    def __init__(
        self,
        observation_size: int,
        action_count: int,
        *,
        learning_rate: float = 0.02,
        ridge: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.observation_size = observation_size
        self.action_count = action_count
        self.learning_rate = learning_rate
        self.ridge = ridge
        self.seed = seed
        self.weights = [
            [0.0 for _ in range(observation_size + 1)]
            for _ in range(action_count)
        ]
        self.action_counts = [0 for _ in range(action_count)]
        self.steps = 0
        self.random = random.Random(seed)

    @staticmethod
    def _features(observation: Sequence[float]) -> list[float]:
        return [1.0, *(float(value) for value in observation)]

    def select_action(
        self, observation: Sequence[float], *, explore: bool = False
    ) -> int:
        features = self._features(observation)
        scores = [
            sum(weight * value for weight, value in zip(row, features))
            for row in self.weights
        ]
        if explore:
            bonus_scale = math.sqrt(math.log(self.steps + 2.0))
            scores = [
                score
                + bonus_scale / math.sqrt(self.action_counts[action] + 1.0)
                for action, score in enumerate(scores)
            ]
        return max(range(self.action_count), key=scores.__getitem__)

    def update(
        self, observation: Sequence[float], action: int, reward: float
    ) -> None:
        features = self._features(observation)
        weights = self.weights[action]
        prediction = sum(weight * value for weight, value in zip(weights, features))
        gradient_scale = self.learning_rate * (float(reward) - prediction)
        for index, value in enumerate(features):
            weights[index] += gradient_scale * value - (
                self.learning_rate * self.ridge * weights[index]
            )
        self.action_counts[action] += 1
        self.steps += 1

    def fit(self, rows: Sequence[dict[str, Any]]) -> "ContextualBandit":
        rows = list(rows)
        self.random.shuffle(rows)
        for row in rows:
            self.update(
                row["observation"], int(row["action"]), float(row["reward"])
            )
        return self

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "model": "contextual_bandit",
                    "observation_size": self.observation_size,
                    "action_count": self.action_count,
                    "learning_rate": self.learning_rate,
                    "ridge": self.ridge,
                    "seed": self.seed,
                    "weights": self.weights,
                    "action_counts": self.action_counts,
                    "steps": self.steps,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return output

    @classmethod
    def load(cls, path: str | Path) -> "ContextualBandit":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            int(value["observation_size"]),
            int(value["action_count"]),
            learning_rate=float(value["learning_rate"]),
            ridge=float(value["ridge"]),
            seed=int(value["seed"]),
        )
        model.weights = [list(row) for row in value["weights"]]
        model.action_counts = [int(item) for item in value["action_counts"]]
        model.steps = int(value["steps"])
        return model
