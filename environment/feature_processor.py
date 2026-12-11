from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ObservationNormalizer:
    mean: tuple[float, ...]
    std: tuple[float, ...]

    @classmethod
    def identity(cls, dimension: int) -> "ObservationNormalizer":
        return cls(tuple(0.0 for _ in range(dimension)), tuple(1.0 for _ in range(dimension)))

    @classmethod
    def fit(cls, vectors: Iterable[Sequence[float]]) -> "ObservationNormalizer":
        rows = [tuple(float(value) for value in vector) for vector in vectors]
        if not rows:
            raise ValueError("Cannot fit an observation normalizer without training rows")
        dimension = len(rows[0])
        if any(len(row) != dimension for row in rows):
            raise ValueError("Normalizer rows must have a consistent dimension")
        count = len(rows)
        mean = tuple(sum(row[index] for row in rows) / count for index in range(dimension))
        variance = tuple(
            sum((row[index] - mean[index]) ** 2 for row in rows) / count
            for index in range(dimension)
        )
        std = tuple(max(math.sqrt(value), 1.0e-6) for value in variance)
        return cls(mean, std)

    @classmethod
    def load(cls, path: str | Path) -> "ObservationNormalizer":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(tuple(values["mean"]), tuple(values["std"]))

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({"mean": self.mean, "std": self.std}, indent=2) + "\n",
            encoding="utf-8",
        )
        return output

    def transform(self, vector: Sequence[float]) -> list[float]:
        if len(vector) != len(self.mean):
            raise ValueError(
                f"Expected {len(self.mean)} observation values, received {len(vector)}"
            )
        return [
            max(-20.0, min(20.0, (float(value) - mean) / std))
            for value, mean, std in zip(vector, self.mean, self.std)
        ]
