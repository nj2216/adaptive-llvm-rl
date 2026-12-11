from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .networks import Adam, Gradient, MLP, softmax


@dataclass(frozen=True)
class PPORolloutItem:
    state: list[float]
    action: int
    reward: float
    done: bool
    old_log_probability: float
    value: float
    next_value: float
    advantage: float = 0.0
    return_value: float = 0.0


class PPOAgent:
    algorithm = "ppo"

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        *,
        seed: int,
        hidden_size: int = 32,
        learning_rate: float = 0.003,
        gamma: float = 0.95,
        gae_lambda: float = 0.9,
        clip_ratio: float = 0.2,
        entropy_coefficient: float = 0.01,
        value_coefficient: float = 0.5,
        update_epochs: int = 3,
    ) -> None:
        self.random = random.Random(seed)
        self.actor = MLP(observation_size, hidden_size, action_size, seed=seed)
        self.critic = MLP(observation_size, hidden_size, 1, seed=seed + 1)
        self.actor_optimizer = Adam(self.actor, learning_rate)
        self.critic_optimizer = Adam(self.critic, learning_rate)
        self.action_size = action_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coefficient = entropy_coefficient
        self.value_coefficient = value_coefficient
        self.update_epochs = update_epochs
        self.rollout: list[PPORolloutItem] = []

    def act(
        self, state: Sequence[float], *, deterministic: bool = False
    ) -> tuple[int, float, float]:
        logits, _ = self.actor.forward(state)
        probabilities = softmax(logits)
        if deterministic:
            action = max(range(self.action_size), key=probabilities.__getitem__)
        else:
            selection = self.random.random()
            cumulative = 0.0
            action = self.action_size - 1
            for candidate, probability in enumerate(probabilities):
                cumulative += probability
                if selection <= cumulative:
                    action = candidate
                    break
        value, _ = self.critic.forward(state)
        probability = max(probabilities[action], 1e-12)
        return action, math.log(probability), value[0]

    def remember(
        self,
        state: Sequence[float],
        action: int,
        reward: float,
        done: bool,
        old_log_probability: float,
        value: float,
        next_state: Sequence[float],
    ) -> None:
        next_value = 0.0 if done else self.critic.forward(next_state)[0][0]
        self.rollout.append(
            PPORolloutItem(
                list(state),
                action,
                reward,
                done,
                old_log_probability,
                value,
                next_value,
            )
        )

    def _with_advantages(self) -> list[PPORolloutItem]:
        values: list[PPORolloutItem] = []
        advantage = 0.0
        for item in reversed(self.rollout):
            delta = (
                item.reward
                + self.gamma * item.next_value * (1.0 - float(item.done))
                - item.value
            )
            advantage = (
                delta
                + self.gamma
                * self.gae_lambda
                * (1.0 - float(item.done))
                * advantage
            )
            values.append(
                PPORolloutItem(
                    state=item.state,
                    action=item.action,
                    reward=item.reward,
                    done=item.done,
                    old_log_probability=item.old_log_probability,
                    value=item.value,
                    next_value=item.next_value,
                    advantage=advantage,
                    return_value=advantage + item.value,
                )
            )
        return list(reversed(values))

    def train(self) -> dict[str, float]:
        if not self.rollout:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        items = self._with_advantages()
        mean_advantage = sum(item.advantage for item in items) / len(items)
        variance = sum(
            (item.advantage - mean_advantage) ** 2 for item in items
        ) / len(items)
        std = max(math.sqrt(variance), 1e-6)
        items = [
            PPORolloutItem(
                **{
                    **item.__dict__,
                    "advantage": (item.advantage - mean_advantage) / std,
                }
            )
            for item in items
        ]
        last_metrics: dict[str, float] = {}
        for _ in range(self.update_epochs):
            actor_gradient = Gradient.zeros(self.actor)
            critic_gradient = Gradient.zeros(self.critic)
            policy_loss = 0.0
            value_loss = 0.0
            entropy_total = 0.0
            scale = 1.0 / len(items)
            for item in items:
                logits, actor_cache = self.actor.forward(item.state)
                probabilities = softmax(logits)
                new_log_probability = math.log(max(probabilities[item.action], 1e-12))
                ratio = math.exp(
                    max(-20.0, min(20.0, new_log_probability - item.old_log_probability))
                )
                unclipped = ratio * item.advantage
                clipped_ratio = max(1.0 - self.clip_ratio, min(1.0 + self.clip_ratio, ratio))
                clipped = clipped_ratio * item.advantage
                ratio_weight = ratio * item.advantage if unclipped <= clipped else 0.0
                entropy = -sum(
                    probability * math.log(max(probability, 1e-12))
                    for probability in probabilities
                )
                entropy_total += entropy * scale
                policy_loss -= min(unclipped, clipped) * scale
                policy_loss -= self.entropy_coefficient * entropy * scale
                logit_gradient = []
                for action, probability in enumerate(probabilities):
                    log_probability_gradient = (
                        1.0 - probability
                        if action == item.action
                        else -probability
                    )
                    entropy_gradient = (
                        -probability
                        * (
                            math.log(max(probability, 1e-12))
                            + entropy
                        )
                    )
                    logit_gradient.append(
                        scale
                        * (
                            -ratio_weight * log_probability_gradient
                            - self.entropy_coefficient * entropy_gradient
                        )
                    )
                actor_gradient.add(self.actor.backward(actor_cache, logit_gradient))

                value_output, critic_cache = self.critic.forward(item.state)
                error = value_output[0] - item.return_value
                value_loss += error * error * self.value_coefficient * scale
                critic_gradient.add(
                    self.critic.backward(
                        critic_cache,
                        [2.0 * error * self.value_coefficient * scale],
                    )
                )
            self.actor_optimizer.step(actor_gradient)
            self.critic_optimizer.step(critic_gradient)
            last_metrics = {
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy_total,
            }
        self.rollout.clear()
        return last_metrics

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "algorithm": self.algorithm,
                    "actor": self.actor.to_dict(),
                    "critic": self.critic.to_dict(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return output

    @classmethod
    def load(cls, path: str | Path, **configuration) -> "PPOAgent":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        agent = cls(**configuration)
        agent.actor = MLP.from_dict(values["actor"])
        agent.critic = MLP.from_dict(values["critic"])
        learning_rate = configuration.get("learning_rate", 0.003)
        agent.actor_optimizer = Adam(agent.actor, learning_rate)
        agent.critic_optimizer = Adam(agent.critic, learning_rate)
        return agent
