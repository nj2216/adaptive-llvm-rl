from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Sequence

from .networks import Adam, Gradient, MLP


@dataclass(frozen=True)
class Transition:
    state: list[float]
    action: int
    reward: float
    next_state: list[float]
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        self.values: Deque[Transition] = deque(maxlen=capacity)
        self.random = random.Random(seed)

    def append(self, transition: Transition) -> None:
        self.values.append(transition)

    def sample(self, size: int) -> list[Transition]:
        if size > len(self.values):
            raise ValueError("Replay buffer is smaller than the requested batch")
        return self.random.sample(list(self.values), size)

    def __len__(self) -> int:
        return len(self.values)


class DQNAgent:
    algorithm = "dqn"

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        *,
        seed: int,
        hidden_size: int = 32,
        learning_rate: float = 0.003,
        gamma: float = 0.95,
        replay_capacity: int = 2048,
        batch_size: int = 16,
        target_update_interval: int = 40,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 500,
    ) -> None:
        self.random = random.Random(seed)
        self.online = MLP(observation_size, hidden_size, action_size, seed=seed)
        self.target = MLP(observation_size, hidden_size, action_size, seed=seed + 1)
        self.target.copy_weights_from(self.online)
        self.optimizer = Adam(self.online, learning_rate)
        self.gamma = gamma
        self.action_size = action_size
        self.replay = ReplayBuffer(replay_capacity, seed + 2)
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.steps = 0
        self.updates = 0

    @property
    def epsilon(self) -> float:
        fraction = min(1.0, self.steps / max(self.epsilon_decay_steps, 1))
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def select_action(
        self, state: Sequence[float], *, explore: bool = True
    ) -> int:
        if explore and self.random.random() < self.epsilon:
            return self.random.randrange(self.action_size)
        values, _ = self.online.forward(state)
        return max(range(self.action_size), key=values.__getitem__)

    def remember(
        self,
        state: Sequence[float],
        action: int,
        reward: float,
        next_state: Sequence[float],
        done: bool,
    ) -> None:
        self.replay.append(
            Transition(list(state), int(action), float(reward), list(next_state), bool(done))
        )
        self.steps += 1

    @staticmethod
    def _argmax(values: Sequence[float]) -> int:
        return max(range(len(values)), key=values.__getitem__)

    def target_value(self, reward: float, next_state: Sequence[float], done: bool) -> float:
        if done:
            return reward
        target_q, _ = self.target.forward(next_state)
        return reward + self.gamma * max(target_q)

    def train_step(self) -> dict[str, float] | None:
        if len(self.replay) < self.batch_size:
            return None
        gradient = Gradient.zeros(self.online)
        loss = 0.0
        td_error = 0.0
        for transition in self.replay.sample(self.batch_size):
            values, cache = self.online.forward(transition.state)
            target = self.target_value(
                transition.reward, transition.next_state, transition.done
            )
            error = values[transition.action] - target
            output_gradient = [0.0 for _ in range(self.action_size)]
            output_gradient[transition.action] = 2.0 * error / self.batch_size
            gradient.add(self.online.backward(cache, output_gradient))
            loss += error * error / self.batch_size
            td_error += abs(error) / self.batch_size
        self.optimizer.step(gradient)
        self.updates += 1
        if self.updates % self.target_update_interval == 0:
            self.target.copy_weights_from(self.online)
        return {"loss": loss, "mean_abs_td_error": td_error}

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        values = {
            "algorithm": self.algorithm,
            "online": self.online.to_dict(),
            "target": self.target.to_dict(),
            "steps": self.steps,
            "updates": self.updates,
        }
        output.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
        return output

    @classmethod
    def load(cls, path: str | Path, **configuration) -> "DQNAgent":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        agent = cls(**configuration)
        agent.online = MLP.from_dict(values["online"])
        agent.target = MLP.from_dict(values["target"])
        agent.optimizer = Adam(agent.online, configuration.get("learning_rate", 0.003))
        agent.steps = int(values["steps"])
        agent.updates = int(values["updates"])
        return agent


class DoubleDQNAgent(DQNAgent):
    algorithm = "double_dqn"

    def target_value(self, reward: float, next_state: Sequence[float], done: bool) -> float:
        if done:
            return reward
        online_q, _ = self.online.forward(next_state)
        selected_action = self._argmax(online_q)
        target_q, _ = self.target.forward(next_state)
        return reward + self.gamma * target_q[selected_action]
