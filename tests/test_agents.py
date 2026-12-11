from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agents.dqn import DoubleDQNAgent, DQNAgent
from agents.ppo import PPOAgent
from agents.networks import MLP
from agents.simple_baselines import (
    LinearContextualBandit,
    OptimizationExample,
    RandomForestBaseline,
)
from environment.reward_calculator import RewardCalculator, RewardWeights


class AgentTests(unittest.TestCase):
    def test_mlp_backprop_has_matching_parameter_shapes(self) -> None:
        network = MLP(3, 4, 2, seed=1)
        _, cache = network.forward([1.0, -1.0, 0.5])
        gradient = network.backward(cache, [0.5, -0.25])
        self.assertEqual(
            (3, 4),
            (len(gradient.weights_hidden), len(gradient.weights_hidden[0])),
        )
        self.assertEqual(
            (4, 2),
            (len(gradient.weights_output), len(gradient.weights_output[0])),
        )

    def test_double_dqn_selects_with_online_and_evaluates_with_target(self) -> None:
        dqn = DQNAgent(2, 3, seed=1, gamma=0.9)
        double = DoubleDQNAgent(2, 3, seed=1, gamma=0.9)
        for agent in (dqn, double):
            agent.online.weights_output = [
                [0.0, 0.0, 0.0] for _ in range(agent.online.hidden_size)
            ]
            agent.online.weights_hidden = [
                [0.0] * agent.online.hidden_size
                for _ in range(agent.online.input_size)
            ]
            agent.online.biases_output = [0.0, 10.0, 0.0]
            agent.target.weights_output = [
                [0.0, 0.0, 0.0] for _ in range(agent.target.hidden_size)
            ]
            agent.target.weights_hidden = [
                [0.0] * agent.target.hidden_size
                for _ in range(agent.target.input_size)
            ]
            agent.target.biases_output = [5.0, 1.0, 2.0]
        state = [0.0, 0.0]
        self.assertAlmostEqual(5.5, dqn.target_value(1.0, state, False))
        self.assertAlmostEqual(1.9, double.target_value(1.0, state, False))
        self.assertEqual(1.0, double.target_value(1.0, state, True))

    def test_replay_training_and_checkpoint_round_trip(self) -> None:
        agent = DoubleDQNAgent(4, 3, seed=7, batch_size=2, target_update_interval=1)
        for index in range(3):
            agent.remember(
                [float(index), 1.0, 0.0, -1.0],
                index % 3,
                0.25 * index,
                [float(index + 1), 1.0, 0.0, -1.0],
                index == 2,
            )
        metrics = agent.train_step()
        self.assertIsNotNone(metrics)
        self.assertGreaterEqual(metrics["loss"], 0.0)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "agent.json"
            agent.save(checkpoint)
            restored = DoubleDQNAgent.load(
                checkpoint,
                observation_size=4,
                action_size=3,
                seed=8,
                batch_size=2,
            )
            self.assertEqual(agent.updates, restored.updates)

    def test_ppo_rollout_normalizes_advantages_and_updates(self) -> None:
        agent = PPOAgent(5, 3, seed=9, update_epochs=1)
        state = [0.1, 0.2, 0.3, 0.4, 0.5]
        for index in range(3):
            action, log_probability, value = agent.act(state)
            agent.remember(
                state,
                action,
                0.5 - 0.1 * index,
                index == 2,
                log_probability,
                value,
                state,
            )
        metrics = agent.train()
        self.assertIn("policy_loss", metrics)
        self.assertIn("entropy", metrics)
        self.assertEqual([], agent.rollout)

    def test_random_forest_round_trip_and_action_selection(self) -> None:
        examples = [
            OptimizationExample((-1.0, 0.0), 0, 0.4),
            OptimizationExample((-0.5, 0.2), 0, 0.5),
            OptimizationExample((0.5, 0.8), 1, 0.9),
            OptimizationExample((1.0, 1.0), 1, 0.8),
        ]
        model = RandomForestBaseline(
            2, 2, seed=31, tree_count=4, min_leaf_size=1
        )
        model.fit(examples)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = model.save(Path(temporary) / "forest.json")
            restored = RandomForestBaseline.load(checkpoint)
            self.assertAlmostEqual(
                model.score((0.8, 0.9), 1),
                restored.score((0.8, 0.9), 1),
            )

    def test_contextual_bandit_learns_rewarded_action(self) -> None:
        bandit = LinearContextualBandit(
            1, 2, seed=17, regularization=0.1, exploration=0.0
        )
        for _ in range(8):
            bandit.update((1.0,), 1, 1.0)
            bandit.update((1.0,), 0, -0.5)
        self.assertEqual(1, bandit.select_action((1.0,), (0, 1)))

    def test_runtime_reward_is_linear_relative_to_o0(self) -> None:
        reference = SimpleNamespace(
            runtime_seconds=2.0, executable_size_bytes=100
        )
        previous = SimpleNamespace(
            runtime_seconds=2.0, executable_size_bytes=100
        )
        improved = SimpleNamespace(
            runtime_seconds=1.0, executable_size_bytes=90
        )
        reward = RewardCalculator(RewardWeights(1.0, 0.0, 0.0), 1.0)
        self.assertAlmostEqual(
            0.5, reward.incremental(reference, previous, improved, 0.1)
        )
        self.assertAlmostEqual(
            0.25,
            reward.terminal(reference, improved, 0.5, 1.0),
        )


if __name__ == "__main__":
    unittest.main()
