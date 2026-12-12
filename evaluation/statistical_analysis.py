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
) -> dict[tuple[str, float, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["method"]),
                float(row.get("search_budget_seconds", 0.0)),
                str(row["program_id"]),
            )
        ].append(row)
    return grouped


def per_program_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    values = []
    for (method, budget, program_id), group in sorted(
        grouped_program_rows(rows).items()
    ):
        correct = [
            row
            for row in group
            if bool(row["correctness"])
            and math.isfinite(float(row.get("speedup", float("nan"))))
        ]
        if not correct:
            raise ValueError(
                f"No correct candidates for {method} at {budget:g}s on "
                f"{program_id}"
            )
        values.append(
            {
                "method": method,
                "program_id": program_id,
                "search_budget_seconds": budget,
                "family": group[0]["family"],
                "split": group[0]["split"],
                "observations": len(group),
                "speedup_geomean": geometric_mean(
                    float(row["speedup"]) for row in correct
                ),
                "runtime_seconds_median": statistics.median(
                    float(row["runtime_seconds"]) for row in correct
                ),
                "runtime_seconds_cv": (
                    statistics.pstdev(
                        float(row["runtime_seconds"]) for row in correct
                    )
                    / statistics.fmean(
                        float(row["runtime_seconds"]) for row in correct
                    )
                    if len(correct) > 1
                    and statistics.fmean(
                        float(row["runtime_seconds"]) for row in correct
                    )
                    else 0.0
                ),
                "runtime_savings_seconds_mean": statistics.mean(
                    float(row.get("runtime_savings_seconds", 0.0))
                    for row in correct
                ),
                "size_reduction_mean": statistics.mean(
                    float(row["size_reduction"]) for row in correct
                ),
                "size_bytes_median": statistics.median(
                    float(row["executable_size_bytes"]) for row in correct
                ),
                "compilation_seconds_median": statistics.median(
                    float(row["compilation_seconds"]) for row in correct
                ),
                "generation_compilation_seconds_median": statistics.median(
                    float(row.get("generation_compilation_seconds", row["compilation_seconds"]))
                    for row in correct
                ),
                "compile_overhead_mean": statistics.mean(
                    float(row["compile_overhead"]) for row in correct
                ),
                "correctness_rate": statistics.mean(
                    float(bool(row["correctness"])) for row in group
                ),
                "invalid_candidate_rate_mean": statistics.mean(
                    float(row.get("invalid_candidate_rate", 0.0))
                    for row in group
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
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in per_program:
        grouped[
            (
                str(row["method"]),
                float(row.get("search_budget_seconds", 0.0)),
            )
        ].append(row)
    result = []
    method_order = sorted(grouped)
    for method_index, (method, budget) in enumerate(method_order):
        values = grouped[(method, budget)]
        speedups = [float(item["speedup_geomean"]) for item in values]
        speedup_ci = bootstrap_interval(speedups, 1701 + method_index)
        result.append(
            {
                "method": method,
                "search_budget_seconds": budget,
                "program_count": len(values),
                "speedup_geomean": geometric_mean(speedups),
                "speedup_ci95_low": speedup_ci[0],
                "speedup_ci95_high": speedup_ci[1],
                "runtime_seconds_median": statistics.median(
                    float(item["runtime_seconds_median"]) for item in values
                ),
                "runtime_savings_seconds_mean": statistics.mean(
                    float(item["runtime_savings_seconds_mean"])
                    for item in values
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
                "invalid_candidate_rate_mean": statistics.mean(
                    float(item["invalid_candidate_rate_mean"]) for item in values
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
        (
            str(row["method"]),
            float(row["search_budget_seconds"]),
            str(row["program_id"]),
        ): row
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
    methods = sorted(
        {
            (str(row["method"]), float(row["search_budget_seconds"]))
            for row in per_program
            if str(row["method"]) != "llvm-O2"
        }
    )
    for method, budget in methods:
        for metric in ("speedup_geomean", "size_reduction_mean"):
            differences = []
            for program in programs:
                candidate = lookup.get((method, budget, program))
                reference = lookup.get(("llvm-O2", 0.0, program))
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
                    "search_budget_seconds": budget,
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
            (
                other["method"],
                float(other["search_budget_seconds"]),
            )
            != (
                row["method"],
                float(row["search_budget_seconds"]),
            )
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
                "search_budget_seconds": row["search_budget_seconds"],
                "speedup_geomean": row["speedup_geomean"],
                "size_reduction_mean": row["size_reduction_mean"],
                "on_pareto_frontier": not dominated,
            }
        )
    return values


def family_summary(
    per_program: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_program:
        grouped[
            (
                str(row["method"]),
                float(row["search_budget_seconds"]),
                str(row["family"]),
            )
        ].append(row)
    values = []
    for (method, budget, family), rows in sorted(grouped.items()):
        values.append(
            {
                "method": method,
                "search_budget_seconds": budget,
                "family": family,
                "program_count": len(rows),
                "speedup_geomean": geometric_mean(
                    float(row["speedup_geomean"]) for row in rows
                ),
                "runtime_savings_seconds_mean": statistics.mean(
                    float(row["runtime_savings_seconds_mean"]) for row in rows
                ),
                "correctness_rate_mean": statistics.mean(
                    float(row["correctness_rate"]) for row in rows
                ),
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


def checkpoint_scalability_rows(
    learning_curve_path: str | Path,
    final_splits: Sequence[str] = ("test",),
) -> list[dict[str, Any]]:
    selected = set(final_splits)
    grouped: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    for row in read_jsonl(learning_curve_path):
        if str(row.get("split")) not in selected:
            continue
        key = (
            str(row["method"]),
            int(row["checkpoint_episode"]),
            int(row["seed"]),
        )
        grouped[key].append(float(row["speedup"]))
    values = []
    for (algorithm, checkpoint_episode, seed), speedups in sorted(grouped.items()):
        values.append(
            {
                "algorithm": algorithm,
                "checkpoint_episode": checkpoint_episode,
                "seed": seed,
                "population": "+".join(sorted(selected)),
                "program_count": len(speedups),
                "speedup_geomean": geometric_mean(speedups),
            }
        )
    return values


def training_efficiency_rows(
    training_manifest_path: str | Path,
    checkpoint_rows: Sequence[dict[str, Any]],
    random_search_path: str | Path,
) -> list[dict[str, Any]]:
    manifest = json.loads(Path(training_manifest_path).read_text(encoding="utf-8"))
    random_rows = [
        row
        for row in read_jsonl(random_search_path)
        if str(row.get("method")) == "fixed-budget-random-search"
        and float(row.get("search_budget_seconds", 0.0)) == 1.0
        and str(row.get("split")) == "test"
    ]
    random_seed_gm = {}
    grouped_random: dict[int, list[float]] = defaultdict(list)
    for row in random_rows:
        grouped_random[int(row["seed"])].append(float(row["speedup"]))
    for seed, speedups in grouped_random.items():
        random_seed_gm[seed] = geometric_mean(speedups)

    training_by_algorithm_seed = {
        (str(row["algorithm"]), int(row["seed"])): row
        for row in manifest
    }
    values = []
    for row in checkpoint_rows:
        training = training_by_algorithm_seed.get(
            (str(row["algorithm"]), int(row["seed"]))
        )
        if training is None:
            continue
        wall_hours = float(training.get("training_wall_seconds", 0.0)) / 3600.0
        random_gm = random_seed_gm.get(int(row["seed"]), float("nan"))
        improvement = float(row["speedup_geomean"])
        efficiency = (
            (improvement - random_gm) / wall_hours
            if wall_hours > 0.0 and math.isfinite(random_gm)
            else 0.0
        )
        values.append(
            {
                "algorithm": row["algorithm"],
                "checkpoint_episode": row["checkpoint_episode"],
                "seed": row["seed"],
                "held_out_speedup_geomean": row["speedup_geomean"],
                "random_search_speedup_geomean": random_gm,
                "improvement_over_random_search": (
                    improvement - random_gm
                    if math.isfinite(random_gm)
                    else float("nan")
                ),
                "training_wall_seconds": float(training.get("training_wall_seconds", 0.0)),
                "training_cpu_seconds": float(training.get("training_cpu_seconds", 0.0)),
                "training_peak_rss_bytes": int(training.get("training_peak_rss_bytes", 0)),
                "training_efficiency_per_wall_hour": efficiency,
            }
        )
    return values


def paired_random_search_tests(
    per_program: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    lookup = {
        (
            str(row["method"]),
            float(row["search_budget_seconds"]),
            str(row["program_id"]),
        ): row
        for row in per_program
    }
    programs = sorted(
        {
            str(row["program_id"])
            for row in per_program
            if str(row["split"]) == "test"
        }
    )
    algorithms = ("ppo", "dqn", "double_dqn")
    raw_tests = []
    for algorithm in algorithms:
        differences = []
        for program in programs:
            candidate = lookup.get((algorithm, 1.0, program))
            random = lookup.get(("fixed-budget-random-search", 1.0, program))
            if candidate is not None and random is not None:
                differences.append(
                    math.log(float(candidate["speedup_geomean"]))
                    - math.log(float(random["speedup_geomean"]))
                )
        statistic, p_value = wilcoxon_signed_rank_exact(differences)
        mean_difference = statistics.mean(differences) if differences else 0.0
        std = statistics.stdev(differences) if len(differences) > 1 else 0.0
        raw_tests.append(
            {
                "method": algorithm,
                "search_budget_seconds": 1.0,
                "metric": "log_speedup_geomean",
                "baseline": "fixed-budget-random-search",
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


def analyze(
    baseline_path: str = "experiments/revised/results/baselines.jsonl",
    agent_path: str = "experiments/revised/results/agents.jsonl",
    ablation_path: str = "experiments/revised/results/ablations.jsonl",
    learning_curve_path: str = "experiments/revised/results/checkpoint_learning_curves.jsonl",
    manifest_path: str = "experiments/revised/results/manifest.json",
    output_directory: str = "reports/revised",
    final_splits: Sequence[str] = ("test", "external"),
) -> dict[str, Path]:
    selected_splits = set(final_splits)
    rows = [
        row
        for row in read_jsonl(baseline_path) + read_jsonl(agent_path)
        if str(row.get("split")) in selected_splits
    ]
    if not rows:
        raise ValueError(
            f"No result rows found for final splits: {sorted(selected_splits)}"
        )
    per_program = per_program_summary(rows)
    summary = method_summary(per_program)
    families = family_summary(per_program)
    tests = paired_tests(per_program)
    random_tests = paired_random_search_tests(per_program)
    tests.extend(random_tests)
    ablations = per_program_summary(read_jsonl(ablation_path))
    curves = training_curve_rows(
        "experiments/revised/logs", manifest_path
    )
    checkpoint_rows = (
        checkpoint_scalability_rows(learning_curve_path, ("test",))
        if Path(learning_curve_path).is_file()
        else []
    )
    efficiency_rows = (
        training_efficiency_rows(
            "experiments/revised/results/training.json",
            checkpoint_rows,
            "experiments/revised/results/fixed_budget_random_search.jsonl",
        )
        if checkpoint_rows
        else []
    )
    outputs = {
        "per_program": write_csv(
            Path(output_directory) / "per_program.csv", per_program
        ),
        "summary": write_csv(Path(output_directory) / "summary.csv", summary),
        "families": write_csv(Path(output_directory) / "family.csv", families),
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
        **(
            {
                "checkpoint_scalability": write_csv(
                    Path(output_directory) / "checkpoint_scalability.csv",
                    checkpoint_rows,
                ),
                "training_efficiency": write_csv(
                    Path(output_directory) / "training_efficiency.csv",
                    efficiency_rows,
                ),
            }
            if checkpoint_rows
            else {}
        ),
    }
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/revised")
    arguments = parser.parse_args()
    for name, path in analyze(output_directory=arguments.output).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
