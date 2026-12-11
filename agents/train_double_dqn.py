from __future__ import annotations

import argparse
import json

from .training import train_agent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int)
    arguments = parser.parse_args()
    print(
        json.dumps(
            train_agent(
                "double_dqn",
                arguments.seed,
                training_episodes=arguments.episodes,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
