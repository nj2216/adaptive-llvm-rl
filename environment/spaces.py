from __future__ import annotations

from math import isfinite
import random
from typing import Any, Sequence

try:  # Use native Gymnasium types when available.
    import numpy as np
    from gymnasium import Env as GymEnv
    from gymnasium.spaces import Box, Discrete

    GYMNASIUM_AVAILABLE = True
except ImportError:  # The fallback intentionally implements the same public API.
    GYMNASIUM_AVAILABLE = False

    class Discrete:
        def __init__(self, n: int, *, seed: int | None = None) -> None:
            self.n = n
            self._generator = random.Random(seed)

        def seed(self, seed: int | None = None) -> list[int | None]:
            self._generator.seed(seed)
            return [seed]

        def sample(self) -> int:
            return self._generator.randrange(self.n)

        def contains(self, item: Any) -> bool:
            return isinstance(item, int) and not isinstance(item, bool) and 0 <= item < self.n

    class Box:
        def __init__(
            self,
            low: float,
            high: float,
            shape: Sequence[int],
            dtype: str = "float32",
        ) -> None:
            self.low = low
            self.high = high
            self.shape = tuple(shape)
            self.dtype = dtype

        def contains(self, value: Sequence[float]) -> bool:
            return (
                len(value) == self.shape[0]
                and all(isfinite(item) and self.low <= item <= self.high for item in value)
            )

        def sample(self) -> list[float]:
            return [0.0 for _ in range(self.shape[0])]

    class GymEnv:
        metadata: dict[str, Any] = {}

        def close(self) -> None:
            pass


def encode_observation(values: Sequence[float]):
    if GYMNASIUM_AVAILABLE:
        return np.asarray(values, dtype=np.float32)
    return list(values)
