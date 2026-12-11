from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


def softmax(logits: Sequence[float]) -> list[float]:
    maximum = max(logits)
    exponentials = [math.exp(max(-60.0, min(60.0, value - maximum))) for value in logits]
    denominator = sum(exponentials)
    return [value / denominator for value in exponentials]


@dataclass
class Gradient:
    weights_hidden: list[list[float]]
    biases_hidden: list[float]
    weights_output: list[list[float]]
    biases_output: list[float]

    @classmethod
    def zeros(cls, network: "MLP") -> "Gradient":
        return cls(
            weights_hidden=[
                [0.0 for _ in range(network.hidden_size)]
                for _ in range(network.input_size)
            ],
            biases_hidden=[0.0 for _ in range(network.hidden_size)],
            weights_output=[
                [0.0 for _ in range(network.output_size)]
                for _ in range(network.hidden_size)
            ],
            biases_output=[0.0 for _ in range(network.output_size)],
        )

    def add(self, other: "Gradient", scale: float = 1.0) -> None:
        for i, row in enumerate(other.weights_hidden):
            for j, value in enumerate(row):
                self.weights_hidden[i][j] += scale * value
        for i, value in enumerate(other.biases_hidden):
            self.biases_hidden[i] += scale * value
        for i, row in enumerate(other.weights_output):
            for j, value in enumerate(row):
                self.weights_output[i][j] += scale * value
        for i, value in enumerate(other.biases_output):
            self.biases_output[i] += scale * value

    def scale(self, factor: float) -> None:
        self.add(
            Gradient(
                weights_hidden=[
                    [value for value in row] for row in self.weights_hidden
                ],
                biases_hidden=list(self.biases_hidden),
                weights_output=[
                    [value for value in row] for row in self.weights_output
                ],
                biases_output=list(self.biases_output),
            ),
            factor - 1.0,
        )


class Adam:
    def __init__(self, network: "MLP", learning_rate: float, epsilon: float = 1e-8) -> None:
        self.network = network
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.step_number = 0
        self.first = Gradient.zeros(network)
        self.second = Gradient.zeros(network)

    def step(self, gradient: Gradient) -> None:
        self.step_number += 1
        correction1 = 1.0 - self.beta1**self.step_number
        correction2 = 1.0 - self.beta2**self.step_number

        def update(parameters: list, first: list, second: list, values: list) -> None:
            for index in range(len(parameters)):
                value = values[index]
                first[index] = self.beta1 * first[index] + (1.0 - self.beta1) * value
                second[index] = (
                    self.beta2 * second[index] + (1.0 - self.beta2) * value * value
                )
                mean = first[index] / correction1
                variance = second[index] / correction2
                parameters[index] -= self.learning_rate * mean / (
                    math.sqrt(variance) + self.epsilon
                )

        for input_index in range(self.network.input_size):
            update(
                self.network.weights_hidden[input_index],
                self.first.weights_hidden[input_index],
                self.second.weights_hidden[input_index],
                gradient.weights_hidden[input_index],
            )
        update(
            self.network.biases_hidden,
            self.first.biases_hidden,
            self.second.biases_hidden,
            gradient.biases_hidden,
        )
        for hidden_index in range(self.network.hidden_size):
            update(
                self.network.weights_output[hidden_index],
                self.first.weights_output[hidden_index],
                self.second.weights_output[hidden_index],
                gradient.weights_output[hidden_index],
            )
        update(
            self.network.biases_output,
            self.first.biases_output,
            self.second.biases_output,
            gradient.biases_output,
        )


class MLP:
    """One-hidden-layer tanh network with explicit backpropagation."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        seed: int,
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        rng = random.Random(seed)
        hidden_scale = math.sqrt(2.0 / max(input_size, 1))
        output_scale = math.sqrt(2.0 / max(hidden_size, 1))
        self.weights_hidden = [
            [rng.gauss(0.0, hidden_scale) for _ in range(hidden_size)]
            for _ in range(input_size)
        ]
        self.biases_hidden = [0.0 for _ in range(hidden_size)]
        self.weights_output = [
            [rng.gauss(0.0, output_scale) for _ in range(output_size)]
            for _ in range(hidden_size)
        ]
        self.biases_output = [0.0 for _ in range(output_size)]

    def forward(
        self, values: Sequence[float]
    ) -> tuple[list[float], tuple[list[float], list[float]]]:
        if len(values) != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} inputs, received {len(values)}"
            )
        inputs = [float(value) for value in values]
        hidden = []
        for hidden_index in range(self.hidden_size):
            activation = self.biases_hidden[hidden_index] + sum(
                inputs[input_index] * self.weights_hidden[input_index][hidden_index]
                for input_index in range(self.input_size)
            )
            hidden.append(math.tanh(activation))
        output = []
        for output_index in range(self.output_size):
            output.append(
                self.biases_output[output_index]
                + sum(
                    hidden[hidden_index]
                    * self.weights_output[hidden_index][output_index]
                    for hidden_index in range(self.hidden_size)
                )
            )
        return output, (inputs, hidden)

    def backward(
        self,
        cache: tuple[list[float], list[float]],
        output_gradient: Sequence[float],
    ) -> Gradient:
        if len(output_gradient) != self.output_size:
            raise ValueError("Output gradient has the wrong dimension")
        inputs, hidden = cache
        gradient = Gradient.zeros(self)
        gradient.biases_output[:] = [float(value) for value in output_gradient]
        hidden_gradient = [0.0 for _ in range(self.hidden_size)]
        for hidden_index in range(self.hidden_size):
            for output_index in range(self.output_size):
                value = float(output_gradient[output_index])
                gradient.weights_output[hidden_index][output_index] = (
                    hidden[hidden_index] * value
                )
                hidden_gradient[hidden_index] += (
                    self.weights_output[hidden_index][output_index] * value
                )
        preactivation_gradient = [
            value * (1.0 - hidden[index] * hidden[index])
            for index, value in enumerate(hidden_gradient)
        ]
        gradient.biases_hidden[:] = preactivation_gradient
        for input_index in range(self.input_size):
            for hidden_index in range(self.hidden_size):
                gradient.weights_hidden[input_index][hidden_index] = (
                    inputs[input_index] * preactivation_gradient[hidden_index]
                )
        return gradient

    def copy_weights_from(self, other: "MLP") -> None:
        if (
            self.input_size,
            self.hidden_size,
            self.output_size,
        ) != (
            other.input_size,
            other.hidden_size,
            other.output_size,
        ):
            raise ValueError("Cannot copy weights between different network shapes")
        self.weights_hidden = [list(row) for row in other.weights_hidden]
        self.biases_hidden = list(other.biases_hidden)
        self.weights_output = [list(row) for row in other.weights_output]
        self.biases_output = list(other.biases_output)

    def to_dict(self) -> dict:
        return {
            "architecture": [self.input_size, self.hidden_size, self.output_size],
            "weights_hidden": self.weights_hidden,
            "biases_hidden": self.biases_hidden,
            "weights_output": self.weights_output,
            "biases_output": self.biases_output,
        }

    @classmethod
    def from_dict(cls, values: dict) -> "MLP":
        architecture = values["architecture"]
        network = cls(architecture[0], architecture[1], architecture[2], seed=0)
        network.weights_hidden = values["weights_hidden"]
        network.biases_hidden = values["biases_hidden"]
        network.weights_output = values["weights_output"]
        network.biases_output = values["biases_output"]
        return network

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return output

    @classmethod
    def load(cls, path: str | Path) -> "MLP":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
