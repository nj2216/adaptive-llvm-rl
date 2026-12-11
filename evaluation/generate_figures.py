from __future__ import annotations

import argparse
import csv
import html
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font:13px sans-serif;fill:#17202a}.title{font-size:20px;font-weight:bold}.axis{stroke:#566573;stroke-width:1}.grid{stroke:#d5d8dc;stroke-width:1}.label{font-size:12px}.value{font-weight:bold}",
        "</style>",
        f'<rect width="100%" height="100%" fill="white"/><text class="title" x="50" y="35">{html.escape(title)}</text>',
    ]


def bar_chart(
    output_path: str | Path,
    title: str,
    values: Sequence[tuple[str, float]],
    *,
    label: str,
    color: str = "#2e86de",
    minimum: float = 0.0,
) -> Path:
    width, left, top, bottom = 900, 250, 70, 55
    row_height = 34
    height = top + row_height * len(values) + bottom
    maximum = max((value for _, value in values), default=1.0)
    lower = min(minimum, min((value for _, value in values), default=minimum))
    span = max(maximum - lower, 1e-9)
    chart_width = width - left - 40
    lines = svg_header(width, height, title)
    for index, (name, value) in enumerate(values):
        y = top + index * row_height
        x_value = left + (value - lower) / span * chart_width
        zero = left + (0.0 - lower) / span * chart_width
        bar_x = min(zero, x_value)
        bar_width = max(1.0, abs(x_value - zero))
        lines.append(
            f'<text class="label" x="{left - 10}" y="{y + 17}" text-anchor="end">{html.escape(name)}</text>'
        )
        lines.append(
            f'<rect x="{bar_x:.2f}" y="{y + 3}" width="{bar_width:.2f}" height="20" fill="{color}"/>'
        )
        lines.append(
            f'<text class="value" x="{max(left + 4, x_value + 5):.2f}" y="{y + 18}">{value:.4f}</text>'
        )
    axis_y = top + row_height * len(values) + 4
    lines.append(f'<line class="axis" x1="{left}" y1="{axis_y}" x2="{width - 30}" y2="{axis_y}"/>')
    lines.append(f'<text x="{left}" y="{height - 18}">{html.escape(label)}</text>')
    lines.append("</svg>")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def pareto_chart(
    rows: Sequence[dict[str, str]], output_path: str | Path
) -> Path:
    width, height, left, top = 900, 620, 90, 70
    chart_width, chart_height = 760, 480
    speedups = [float(row["speedup_geomean"]) for row in rows]
    reductions = [float(row["size_reduction_mean"]) for row in rows]
    x_min, x_max = min(reductions), max(reductions)
    y_min, y_max = min(speedups), max(speedups)
    x_span, y_span = max(x_max - x_min, 1e-6), max(y_max - y_min, 1e-6)
    lines = svg_header(width, height, "Runtime-speedup and code-size Pareto frontier")
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        x = left + fraction * chart_width
        y = top + chart_height - fraction * chart_height
        lines.append(f'<line class="grid" x1="{x}" y1="{top}" x2="{x}" y2="{top + chart_height}"/>')
        lines.append(f'<line class="grid" x1="{left}" y1="{y}" x2="{left + chart_width}" y2="{y}"/>')
        lines.append(f'<text x="{x}" y="{top + chart_height + 22}" text-anchor="middle">{x_min + fraction * x_span:.3f}</text>')
        lines.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">{y_min + (1-fraction) * y_span:.3f}</text>')
    for row in rows:
        x_value, y_value = (
            float(row["size_reduction_mean"]),
            float(row["speedup_geomean"]),
        )
        x = left + (x_value - x_min) / x_span * chart_width
        y = top + chart_height - (y_value - y_min) / y_span * chart_height
        frontier = row["on_pareto_frontier"].lower() == "true"
        color = "#e74c3c" if frontier else "#2980b9"
        lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="{color}"/>')
        lines.append(f'<text class="label" x="{x + 10:.2f}" y="{y - 5:.2f}">{html.escape(row["method"])}</text>')
    lines.append(f'<text x="{left + chart_width / 2}" y="{height - 20}" text-anchor="middle">Mean O0 code-size reduction</text>')
    lines.append(f'<text transform="translate(25 {top + chart_height / 2}) rotate(-90)" text-anchor="middle">Geometric-mean O0 speedup</text>')
    lines.append("</svg>")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def training_chart(rows: Sequence[dict[str, str]], output_path: str | Path) -> Path:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(row["algorithm"], int(row["episode"]))].append(
            float(row["episode_reward"])
        )
    algorithms = sorted({algorithm for algorithm, _ in grouped})
    width, height, left, top = 900, 560, 80, 70
    chart_width, chart_height = 770, 410
    all_values = [sum(values) / len(values) for values in grouped.values()]
    low, high = min(all_values), max(all_values)
    span = max(high - low, 1e-6)
    max_episode = max(episode for _, episode in grouped)
    colors = {"dqn": "#3498db", "double_dqn": "#9b59b6", "ppo": "#e67e22"}
    lines = svg_header(width, height, "Mean training reward by independent seed")
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        y = top + chart_height - fraction * chart_height
        lines.append(f'<line class="grid" x1="{left}" y1="{y}" x2="{left + chart_width}" y2="{y}"/>')
        lines.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">{low + fraction * span:.3f}</text>')
    for algorithm in algorithms:
        points = []
        for episode in sorted(item for name, item in grouped if name == algorithm):
            values = grouped[(algorithm, episode)]
            mean = sum(values) / len(values)
            x = left + episode / max(max_episode, 1) * chart_width
            y = top + chart_height - (mean - low) / span * chart_height
            points.append((x, y))
        lines.append(
            f'<polyline fill="none" stroke="{colors.get(algorithm, "#2c3e50")}" stroke-width="3" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}"/>'
        )
        lines.append(f'<text x="{left + 15}" y="{top + 22 + 20 * algorithms.index(algorithm)}" fill="{colors.get(algorithm, "#2c3e50")}">{html.escape(algorithm)}</text>')
    lines.append(f'<text x="{left + chart_width / 2}" y="{height - 20}" text-anchor="middle">Training episode</text>')
    lines.append("</svg>")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def confidence_bar_chart(
    rows: Sequence[dict[str, str]], output_path: str | Path
) -> Path:
    width, left, top, bottom = 1000, 300, 70, 55
    row_height = 36
    height = top + row_height * len(rows) + bottom
    low = min(float(row["speedup_ci95_low"]) for row in rows)
    high = max(float(row["speedup_ci95_high"]) for row in rows)
    span = max(high - low, 1e-9)
    chart_width = width - left - 50
    lines = svg_header(height=height, width=width, title="Runtime speedup with 95% program-bootstrap intervals")
    for index, row in enumerate(rows):
        y = top + index * row_height + 18
        value = float(row["speedup_geomean"])
        lower = float(row["speedup_ci95_low"])
        upper = float(row["speedup_ci95_high"])
        x = left + (value - low) / span * chart_width
        x_low = left + (lower - low) / span * chart_width
        x_high = left + (upper - low) / span * chart_width
        lines.append(f'<text class="label" x="{left - 10}" y="{y + 4}" text-anchor="end">{html.escape(row["method"])}</text>')
        lines.append(f'<line x1="{x_low:.2f}" y1="{y}" x2="{x_high:.2f}" y2="{y}" stroke="#2c3e50" stroke-width="2"/>')
        lines.append(f'<line x1="{x_low:.2f}" y1="{y - 6}" x2="{x_low:.2f}" y2="{y + 6}" stroke="#2c3e50"/>')
        lines.append(f'<line x1="{x_high:.2f}" y1="{y - 6}" x2="{x_high:.2f}" y2="{y + 6}" stroke="#2c3e50"/>')
        lines.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="#e67e22"/>')
        lines.append(f'<text class="value" x="{x_high + 8:.2f}" y="{y + 4}">{value:.3f}</text>')
    lines.append("</svg>")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def budget_chart(rows: Sequence[dict[str, str]], output_path: str | Path) -> Path:
    points: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        method = row["method"]
        marker = "-B="
        if marker not in method or not method.endswith("s"):
            continue
        prefix, budget = method.rsplit(marker, 1)
        try:
            points[prefix].append((float(budget[:-1]), float(row["speedup_geomean"])))
        except ValueError:
            continue
    if not points:
        return bar_chart(output_path, "Search budget versus performance", [("no budget records", 0.0)], label="Speedup")
    width, height, left, top = 900, 560, 80, 70
    chart_width, chart_height = 760, 400
    all_x = sorted({point[0] for values in points.values() for point in values})
    all_y = [point[1] for values in points.values() for point in values]
    low_y, high_y = min(all_y), max(all_y)
    y_span = max(high_y - low_y, 1e-6)
    palette = ["#2874a6", "#c0392b", "#229954", "#8e44ad", "#d68910", "#566573"]
    lines = svg_header(width, height, "Search compiler-time budget versus speedup")
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        y = top + chart_height - fraction * chart_height
        lines.append(f'<line class="grid" x1="{left}" y1="{y}" x2="{left + chart_width}" y2="{y}"/>')
        lines.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">{low_y + fraction * y_span:.3f}</text>')
    for index, (method, values) in enumerate(sorted(points.items())):
        ordered = sorted(values)
        positions = []
        for budget, value in ordered:
            x = left + (all_x.index(budget) / max(len(all_x) - 1, 1)) * chart_width
            y = top + chart_height - (value - low_y) / y_span * chart_height
            positions.append((x, y))
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{palette[index % len(palette)]}"/>')
        lines.append(f'<polyline fill="none" stroke="{palette[index % len(palette)]}" stroke-width="3" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in positions)}"/>')
        lines.append(f'<text x="{left + chart_width - 150}" y="{top + 20 + index * 18}" fill="{palette[index % len(palette)]}">{html.escape(method)}</text>')
    for x_index, budget in enumerate(all_x):
        x = left + x_index / max(len(all_x) - 1, 1) * chart_width
        lines.append(f'<text x="{x:.1f}" y="{top + chart_height + 22}" text-anchor="middle">{budget:g}s</text>')
    lines.append("</svg>")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def paired_overhead_chart(rows: Sequence[dict[str, str]], output_path: str | Path) -> Path:
    width, left, top = 1000, 300, 70
    row_height, series_width = 42, 220
    height = top + row_height * len(rows) + 60
    chart_width = width - left - 80
    search_max = max((float(row["search_wall_seconds_mean"]) for row in rows), default=1.0)
    generation_max = max((float(row["generation_compilation_seconds_median"]) for row in rows), default=1.0)
    lines = svg_header(width, height, "Search compiler time and final generation time")
    for index, row in enumerate(rows):
        y = top + index * row_height
        search = float(row["search_wall_seconds_mean"])
        generation = float(row["generation_compilation_seconds_median"])
        search_width = search / max(search_max, 1e-12) * (chart_width - series_width)
        generation_width = generation / max(generation_max, 1e-12) * series_width
        lines.append(f'<text x="{left - 10}" y="{y + 17}" text-anchor="end">{html.escape(row["method"])}</text>')
        lines.append(f'<rect x="{left}" y="{y + 3}" width="{search_width:.2f}" height="12" fill="#2874a6"/>')
        lines.append(f'<rect x="{left}" y="{y + 20}" width="{generation_width:.2f}" height="8" fill="#e67e22"/>')
        lines.append(f'<text x="{left + 8}" y="{y + 14}">{search:.3f}s search</text>')
        lines.append(f'<text x="{left + generation_width + 5:.2f}" y="{y + 28}">{generation:.3f}s generation</text>')
    lines.append("</svg>")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def generate(report_directory: str = "reports") -> list[Path]:
    root = Path(report_directory)
    figures = root / "figures"
    summary = read_csv(root / "summary.csv")
    ablation_rows = read_csv(root / "ablations.csv")
    ablation = []
    for method in sorted({row["method"] for row in ablation_rows}):
        values = [float(row["speedup_geomean"]) for row in ablation_rows if row["method"] == method]
        ablation.append((method.replace("ablation:", ""), geometric_exponent(values)))
    outputs = [
        confidence_bar_chart(summary, figures / "runtime_speedup.svg"),
        budget_chart(summary, figures / "search_budget.svg"),
        training_chart(read_csv(root / "training_curves.csv"), figures / "training_convergence.svg"),
        paired_overhead_chart(summary, figures / "compilation_overhead.svg"),
        bar_chart(figures / "reward_ablation.svg", "Reward and feature ablation", ablation, label="Geometric-mean speedup", color="#c0392b", minimum=0.0),
        pareto_chart(read_csv(root / "pareto.csv"), figures / "pareto.svg"),
    ]
    per_program_path = root / "per_program.csv"
    if per_program_path.exists():
        values = sorted(
            (f'{row["method"]} | {row["program_id"]}', float(row["speedup_geomean"]))
            for row in read_csv(per_program_path)
        )
        outputs.append(bar_chart(figures / "per_program.svg", "Per-program speedup", values, label="Speedup", color="#16a085"))
    family_path = root / "family_holdout_summary.csv"
    if family_path.exists():
        values = [
            (f'{row["workload_family"]} | {row["method"]}', float(row["speedup_geomean"]))
            for row in read_csv(family_path)
        ]
        outputs.append(bar_chart(figures / "generalization.svg", "Leave-one-family-out generalization", values, label="Geometric-mean speedup", color="#8e44ad"))
    return outputs


def geometric_exponent(values: Sequence[float]) -> float:
    return math.exp(sum(math.log(max(value, 1e-9)) for value in values) / len(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", default="reports")
    arguments = parser.parse_args()
    for path in generate(arguments.reports):
        print(path)


if __name__ == "__main__":
    main()
