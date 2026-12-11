from __future__ import annotations

import argparse
import csv
import itertools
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
                "workload_family": group[0].get(
                    "workload_family", group[0]["family"]
                ),
                "split": group[0]["split"],
                "observations": len(group),
                "speedup_geomean": geometric_mean(
                    float(row["speedup"]) for row in group
                ),
                "runtime_seconds_median": statistics.median(
                    float(row["runtime_seconds"]) for row in group
                ),
                "runtime_mad_seconds_median": statistics.median(
                    float(row.get("runtime_mad_seconds") or 0.0) for row in group
                ),
                "absolute_runtime_savings_seconds_median": statistics.median(
                    float(row.get("reference_runtime_seconds", row["runtime_seconds"]))
                    - float(row["runtime_seconds"])
                    for row in group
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
                "failed_candidate_attempts_mean": statistics.mean(
                    float(row.get("failed_candidate_attempts", 0)) for row in group
                ),
                "invalid_candidate_rate_mean": statistics.mean(
                    float(row.get("invalid_candidate_rate", 0.0)) for row in group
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


def family_transfer_summary(
    rows: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    per_program = per_program_summary(rows)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_program:
        grouped[(row["workload_family"], row["method"])].append(row)
    o2 = {
        family: geometric_mean(
            item["speedup_geomean"] for item in values
        )
        for (family, method), values in grouped.items()
        if method == "llvm-O2"
    }
    summary = []
    for (family, method), values in sorted(grouped.items()):
        speedup = geometric_mean(item["speedup_geomean"] for item in values)
        baseline = o2.get(family, float("nan"))
        summary.append(
            {
                "workload_family": family,
                "method": method,
                "program_count": len(values),
                "speedup_geomean": speedup,
                "o2_geomean": baseline,
                "difference_from_o2": speedup - baseline,
            }
        )
    return summary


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
                "runtime_mad_seconds_median": statistics.median(
                    float(item["runtime_mad_seconds_median"]) for item in values
                ),
                "absolute_runtime_savings_seconds_median": statistics.median(
                    float(item["absolute_runtime_savings_seconds_median"])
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
                "search_wall_seconds_mean": statistics.mean(
                    float(item["search_wall_seconds_mean"]) for item in values
                ),
                "candidate_evaluations_mean": statistics.mean(
                    float(item["candidate_evaluations_mean"]) for item in values
                ),
                "failed_candidate_attempts_mean": statistics.mean(
                    float(item["failed_candidate_attempts_mean"]) for item in values
                ),
                "invalid_candidate_rate_mean": statistics.mean(
                    float(item["invalid_candidate_rate_mean"]) for item in values
                ),
            }
        )
    return result


def per_seed_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), str(row.get("seed")))].append(row)
    summary = []
    for (method, seed), group in sorted(grouped.items()):
        summary.append(
            {
                "method": method,
                "seed": seed,
                "program_count": len({str(row["program_id"]) for row in group}),
                "speedup_geomean": geometric_mean(
                    float(row["speedup"]) for row in group
                ),
                "runtime_seconds_median": statistics.median(
                    float(row["runtime_seconds"]) for row in group
                ),
                "correctness_rate": statistics.mean(
                    float(bool(row["correctness"])) for row in group
                ),
                "failure_rate": 1.0
                - statistics.mean(float(bool(row["correctness"])) for row in group),
                "failed_candidate_attempts": sum(
                    int(row.get("failed_candidate_attempts", 0)) for row in group
                ),
            }
        )
    return summary


def wilcoxon_signed_rank_exact(values: Sequence[float]) -> tuple[float, float]:
    nonzero = [(index, abs(value), value > 0.0) for index, value in enumerate(values) if value != 0.0]
    if len(nonzero) > 15:
        ordered = sorted(nonzero, key=lambda item: item[1])
        positive_rank = 0.0
        start = 0
        while start < len(ordered):
            end = start + 1
            while end < len(ordered) and ordered[end][1] == ordered[start][1]:
                end += 1
            average_rank = ((start + 1) + end) / 2.0
            if any(item[2] for item in ordered[start:end]):
                positive_rank += average_rank * sum(
                    item[2] for item in ordered[start:end]
                )
            start = end
        count = len(nonzero)
        total = count * (count + 1) / 2.0
        statistic = min(positive_rank, total - positive_rank)
        expected = count * (count + 1) / 4.0
        variance = count * (count + 1) * (2 * count + 1) / 24.0
        z = (statistic - expected + 0.5) / math.sqrt(variance)
        p_value = math.erfc(abs(z) / math.sqrt(2.0))
        return statistic, min(1.0, p_value)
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
    less_equal = 0
    total = 1 << len(ordered)
    for signs in itertools.product((False, True), repeat=len(ordered)):
        positive = sum(
            rank for rank, sign in zip(ranks, signs) if sign
        )
        candidate = min(positive, total_rank - positive)
        if candidate <= observed:
            less_equal += 1
    return observed, less_equal / total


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
    methods = sorted(
        method for method in {
            str(row["method"]) for row in per_program
        }
        if method != "llvm-O2"
    )
    for method in methods:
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
                    "test_type": (
                        "exact" if sum(value != 0.0 for value in differences) <= 15
                        else "normal_approximation"
                    ),
                    "p_value": p_value,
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
            direct = Path(log_directory) / f"{algorithm}-seed-{seed}.jsonl"
            selected = (
                Path(log_directory)
                / f"model-selection-{algorithm}-seed-{seed}.jsonl"
            )
            path = selected if selected.exists() else direct
            if not path.exists():
                continue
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


def training_cost_rows(manifest_path: str | Path) -> list[dict[str, Any]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return [
        {
            "algorithm": summary["algorithm"],
            "seed": summary["seed"],
            "episodes": summary["episodes"],
            "training_wall_seconds": summary["training_wall_seconds"],
        }
        for summary in manifest.get("training_summaries", [])
    ]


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
        "per_seed": write_csv(
            Path(output_directory) / "per_seed.csv", per_seed_summary(rows)
        ),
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
        "external_programs": write_csv(
            Path(output_directory) / "external_programs.csv",
            [row for row in per_program if row["split"] == "external"],
        ),
    }
    training_costs = training_cost_rows(manifest_path)
    if training_costs:
        outputs["training_costs"] = write_csv(
            Path(output_directory) / "training_costs.csv", training_costs
        )
    family_holdout_path = Path("experiments/results/family_holdouts.jsonl")
    if family_holdout_path.exists():
        family_rows = read_jsonl(family_holdout_path)
        outputs["family_holdouts"] = write_csv(
            Path(output_directory) / "family_holdouts.csv",
            per_program_summary(family_rows),
        )
        outputs["family_holdout_summary"] = write_csv(
            Path(output_directory) / "family_holdout_summary.csv",
            family_transfer_summary(family_rows),
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports")
    arguments = parser.parse_args()
    for name, path in analyze(output_directory=arguments.output).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
