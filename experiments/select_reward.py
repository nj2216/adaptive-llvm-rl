from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from evaluation.statistical_analysis import geometric_mean, per_program_summary, read_jsonl


ELIGIBLE_VARIANTS = {
    "runtime-only",
    "runtime-plus-compilation",
    "runtime-plus-size",
    "penalty-0_00",
    "penalty-0_05",
    "penalty-0_10",
    "penalty-0_20",
    "penalty-0_30",
    "early-termination-incentive",
}


def select_reward(
    *,
    ablation_path: str = "experiments/results/ablations.jsonl",
    output_path: str = "experiments/results/selected_reward.json",
) -> Path:
    rows = read_jsonl(ablation_path)
    if any(row.get("split") in {"test", "external"} for row in rows):
        raise RuntimeError("Reward selection requires validation-only ablation rows")
    with Path("configs/ablations.yaml").open("r", encoding="utf-8") as stream:
        configuration = yaml.safe_load(stream)
    definitions = {
        str(value["name"]): value for value in configuration["variants"]
    }
    candidates = []
    for method, variants in __group_rows(rows).items():
        variant = method.removeprefix("ablation:")
        if variant not in ELIGIBLE_VARIANTS:
            continue
        per_program = per_program_summary(variants)
        score = geometric_mean(row["speedup_geomean"] for row in per_program)
        failure_rate = 1.0 - sum(
            bool(row["correctness"]) for row in variants
        ) / len(variants)
        candidates.append(
            {
                "variant": variant,
                "validation_geomean_speedup": score,
                "validation_failure_rate": failure_rate,
                "program_count": len({row["program_id"] for row in variants}),
                "seed_count": len(
                    {row["seed"] for row in variants if row.get("seed") is not None}
                ),
                "definition": definitions[variant],
            }
        )
    if not candidates:
        raise RuntimeError("No eligible reward variants were found")
    selected = max(
        candidates,
        key=lambda item: (
            item["validation_geomean_speedup"],
            -item["validation_failure_rate"],
        ),
    )
    payload = {
        "selection_split": "validation",
        "frozen": True,
        "selected": selected,
        "candidates": sorted(
            candidates,
            key=lambda item: item["validation_geomean_speedup"],
            reverse=True,
        ),
        "test_programs_used": False,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def __group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["method"]), []).append(row)
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ablations", default="experiments/results/ablations.jsonl"
    )
    parser.add_argument(
        "--output", default="experiments/results/selected_reward.json"
    )
    arguments = parser.parse_args()
    print(select_reward(ablation_path=arguments.ablations, output_path=arguments.output))


if __name__ == "__main__":
    main()
