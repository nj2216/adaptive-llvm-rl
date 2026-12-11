from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_csv(path: str | Path, rows: Sequence[dict[str, Any]]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {output}")
    fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    return output


def geometric_mean(values: Iterable[float]) -> float:
    items = [value for value in values if value > 0.0 and math.isfinite(value)]
    if not items:
        return float("nan")
    return math.exp(sum(math.log(value) for value in items) / len(items))


def grouped_program_rows(
    rows: Sequence[dict[str, Any]]
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), str(row["program_id"]))].append(row)
    return grouped


def per_program_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    values = []
    for (method, program_id), group in sorted(grouped_program_rows(rows).items()):
        values.append(
            {
                "method": method,
                "program_id": program_id,
                "family": group[0]["family"],
                "split": group[0]["split"],
                "observations": len(group),
                "speedup_geomean": geometric_mean(
                    float(row["speedup"]) for row in group
                ),
                "runtime_seconds_median": statistics.median(
                    float(row["runtime_seconds"]) for row in group
                ),
                "size_reduction_mean": statistics.mean(
                    float(row["size_reduction"]) for row in group
                ),
                "size_bytes_median": statistics.median(
                    float(row["executable_size_bytes"]) for row in group
                ),
                "compilation_seconds_median": statistics.median(
                    float(row["compilation_seconds"]) for row in group
                ),
                "generation_compilation_seconds_median": statistics.median(
                    float(row.get("generation_compilation_seconds", row["compilation_seconds"]))
                    for row in group
                ),
                "compile_overhead_mean": statistics.mean(
                    float(row["compile_overhead"]) for row in group
                ),
                "correctness_rate": statistics.mean(
                    float(bool(row["correctness"])) for row in group
                ),
                "search_wall_seconds_mean": statistics.mean(
                    float(row["search_wall_seconds"]) for row in group
                ),
                "candidate_evaluations_mean": statistics.mean(
                    float(row["candidate_evaluations"]) for row in group
                ),
            }
        )
    return values


def bootstrap_interval(
    values: Sequence[float], seed: int, samples: int = 2000
) -> tuple[float, float]:
    if len(values) < 2:
        return (values[0], values[0]) if values else (float("nan"), float("nan"))
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        sample = [rng.choice(values) for _ in values]
        estimates.append(geometric_mean(sample))
    estimates.sort()
    lower = estimates[int(0.025 * len(estimates))]
    upper = estimates[int(0.975 * len(estimates)) - 1]
    return lower, upper


def method_summary(
    per_program: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_program:
        grouped[str(row["method"])].append(row)
    result = []
    method_order = sorted(grouped)
    for method_index, method in enumerate(method_order):
        values = grouped[method]
        speedups = [float(item["speedup_geomean"]) for item in values]
        speedup_ci = bootstrap_interval(speedups, 1701 + method_index)
        result.append(
            {
                "method": method,
                "program_count": len(values),
                "speedup_geomean": geometric_mean(speedups),
                "speedup_ci95_low": speedup_ci[0],
                "speedup_ci95_high": speedup_ci[1],
                "runtime_seconds_median": statistics.median(
                    float(item["runtime_seconds_median"]) for item in values
                ),
                "size_reduction_mean": statistics.mean(
                    float(item["size_reduction_mean"]) for item in values
                ),
                "size_bytes_median": statistics.median(
                    float(item["size_bytes_median"]) for item in values
                ),
                "compilation_seconds_median": statistics.median(
                    float(item["compilation_seconds_median"]) for item in values
                ),
                "generation_compilation_seconds_median": statistics.median(
                    float(item["generation_compilation_seconds_median"])
                    for item in values
                ),
                "compile_overhead_mean": statistics.mean(
                    float(item["compile_overhead_mean"]) for item in values
                ),
                "correctness_rate": statistics.mean(
                    float(item["correctness_rate"]) for item in values
                ),
                "search_wall_seconds_mean": statistics.mean(
                    float(item["search_wall_seconds_mean"]) for item in values
                ),
                "candidate_evaluations_mean": statistics.mean(
                    float(item["candidate_evaluations_mean"]) for item in values
                ),
            }
        )
    return result


def wilcoxon_signed_rank_exact(values: Sequence[float]) -> tuple[float, float]:
    nonzero = [(index, abs(value), value > 0.0) for index, value in enumerate(values) if value != 0.0]
    if not nonzero:
        return 0.0, 1.0
    ordered = sorted(nonzero, key=lambda item: item[1])
    ranks = [0.0 for _ in nonzero]
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][1] == ordered[start][1]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for index in range(start, end):
            ranks[index] = average_rank
        start = end
    observed_positive = sum(rank for rank, item in zip(ranks, ordered) if item[2])
    total_rank = sum(ranks)
    observed = min(observed_positive, total_rank - observed_positive)
    # Tied ranks can be half-integers; doubling keeps subset sums integral.
    scaled_ranks = [int(rank * 2) for rank in ranks]
    counts = [1] + [0] * sum(scaled_ranks)
    reachable = 0
    for rank in scaled_ranks:
        for subtotal in range(reachable, -1, -1):
            counts[subtotal + rank] += counts[subtotal]
        reachable += rank
    observed_scaled = int(observed * 2)
    less_equal = sum(
        count
        for subtotal, count in enumerate(counts)
        if min(subtotal, reachable - subtotal) <= observed_scaled
    )
    return observed, less_equal / (1 << len(ordered))


def paired_tests(
    per_program: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    lookup = {
        (str(row["method"]), str(row["program_id"])): row
        for row in per_program
    }
    programs = sorted(
        {
            str(row["program_id"])
            for row in per_program
            if str(row["method"]) == "llvm-O2"
        }
    )
    raw_tests = []
    for method in ("ppo", "dqn", "double_dqn"):
        for metric in ("speedup_geomean", "size_reduction_mean"):
            differences = []
            for program in programs:
                candidate = lookup.get((method, program))
                reference = lookup.get(("llvm-O2", program))
                if candidate is not None and reference is not None:
                    differences.append(
                        float(candidate[metric]) - float(reference[metric])
                    )
            statistic, p_value = wilcoxon_signed_rank_exact(differences)
            mean_difference = statistics.mean(differences) if differences else 0.0
            std = statistics.stdev(differences) if len(differences) > 1 else 0.0
            raw_tests.append(
                {
                    "method": method,
                    "metric": metric,
                    "baseline": "llvm-O2",
                    "paired_programs": len(differences),
                    "mean_difference": mean_difference,
                    "effect_size_dz": mean_difference / std if std else 0.0,
                    "wilcoxon_statistic": statistic,
                    "p_value_exact": p_value,
                }
            )
    ordered = sorted(raw_tests, key=lambda row: float(row["p_value_exact"]))
    running = 0.0
    for index, row in enumerate(ordered, start=1):
        running = max(running, (len(ordered) - index + 1) * float(row["p_value_exact"]))
        row["p_value_holm"] = min(1.0, running)
    return ordered


def pareto_frontier(summary: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    values = []
    for row in summary:
        dominated = any(
            other["method"] != row["method"]
            and float(other["speedup_geomean"])
            >= float(row["speedup_geomean"])
            and float(other["size_reduction_mean"])
            >= float(row["size_reduction_mean"])
            and (
                float(other["speedup_geomean"])
                > float(row["speedup_geomean"])
                or float(other["size_reduction_mean"])
                > float(row["size_reduction_mean"])
            )
            for other in summary
        )
        values.append(
            {
                "method": row["method"],
                "speedup_geomean": row["speedup_geomean"],
                "size_reduction_mean": row["size_reduction_mean"],
                "on_pareto_frontier": not dominated,
            }
        )
    return values


def training_curve_rows(
    log_directory: str | Path, manifest_path: str | Path
) -> list[dict[str, Any]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    seeds = manifest["selected_seeds"]
    rows = []
    for algorithm in manifest["study"]["algorithms"]:
        for seed in seeds:
            path = Path(log_directory) / f"{algorithm}-seed-{seed}.jsonl"
            for value in read_jsonl(path):
                rows.append(
                    {
                        "algorithm": algorithm,
                        "seed": seed,
                        "episode": value["episode"],
                        "episode_reward": value["episode_reward"],
                    }
                )
    return rows


def analyze(
    baseline_path: str = "experiments/results/baselines.jsonl",
    agent_path: str = "experiments/results/agents.jsonl",
    ablation_path: str = "experiments/results/ablations.jsonl",
    manifest_path: str = "experiments/results/manifest.json",
    output_directory: str = "reports",
) -> dict[str, Path]:
    rows = read_jsonl(baseline_path) + read_jsonl(agent_path)
    per_program = per_program_summary(rows)
    summary = method_summary(per_program)
    tests = paired_tests(per_program)
    ablations = per_program_summary(read_jsonl(ablation_path))
    curves = training_curve_rows("experiments/logs", manifest_path)
    outputs = {
        "per_program": write_csv(
            Path(output_directory) / "per_program.csv", per_program
        ),
        "summary": write_csv(Path(output_directory) / "summary.csv", summary),
        "statistics": write_csv(
            Path(output_directory) / "statistical_tests.csv", tests
        ),
        "pareto": write_csv(
            Path(output_directory) / "pareto.csv", pareto_frontier(summary)
        ),
        "ablations": write_csv(
            Path(output_directory) / "ablations.csv", ablations
        ),
        "training_curves": write_csv(
            Path(output_directory) / "training_curves.csv", curves
        ),
    }
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports")
    arguments = parser.parse_args()
    for name, path in analyze(output_directory=arguments.output).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
