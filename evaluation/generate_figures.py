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


def _method_label(row: dict[str, str]) -> str:
    budget = float(row.get("search_budget_seconds", 0.0))
    return (
        f'{row["method"]} @ {budget:g}s'
        if budget > 0.0
        else row["method"]
    )


def budget_chart(
    rows: Sequence[dict[str, str]], output_path: str | Path
) -> Path:
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        budget = float(row.get("search_budget_seconds", 0.0))
        if budget > 0.0:
            grouped[row["method"]].append(
                (budget, float(row["speedup_geomean"]))
            )
    width, height, left, top = 900, 560, 90, 70
    chart_width, chart_height = 760, 410
    points = [point for values in grouped.values() for point in values]
    if not points:
        return bar_chart(
            output_path,
            "Search budget versus performance (no budget rows)",
            [("unavailable", 0.0)],
            label="Geometric-mean speedup",
        )
    x_values = sorted({budget for budget, _ in points})
    low = min(value for _, value in points)
    high = max(value for _, value in points)
    y_span = max(high - low, 1e-6)
    colors = [
        "#2980b9",
        "#8e44ad",
        "#d35400",
        "#27ae60",
        "#c0392b",
        "#16a085",
        "#7f8c8d",
    ]
    lines = svg_header(width, height, "Search budget versus runtime performance")
    for index, budget in enumerate(x_values):
        x = left + index / max(len(x_values) - 1, 1) * chart_width
        lines.append(
            f'<line class="grid" x1="{x}" y1="{top}" x2="{x}" y2="{top + chart_height}"/>'
        )
        lines.append(
            f'<text x="{x}" y="{top + chart_height + 22}" text-anchor="middle">{budget:g}s</text>'
        )
    for method_index, (method, values) in enumerate(sorted(grouped.items())):
        color = colors[method_index % len(colors)]
        coordinates = []
        for budget, speedup in sorted(values):
            x = left + x_values.index(budget) / max(len(x_values) - 1, 1) * chart_width
            y = top + chart_height - (speedup - low) / y_span * chart_height
            coordinates.append((x, y))
            lines.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}"/>'
            )
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="3" '
            f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in coordinates)}"/>'
        )
        lines.append(
            f'<text x="{left + 10}" y="{top + 20 + 18 * method_index}" '
            f'fill="{color}">{html.escape(method)}</text>'
        )
    lines.append("</svg>")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def generate(report_directory: str = "reports/revised") -> list[Path]:
    root = Path(report_directory)
    figures = root / "figures"
    summary = read_csv(root / "summary.csv")
    performance = sorted(
        (_method_label(row), float(row["speedup_geomean"])) for row in summary
    )
    size = sorted(
        (_method_label(row), float(row["size_reduction_mean"])) for row in summary
    )
    compilation = sorted(
        (
            _method_label(row),
            float(row["generation_compilation_seconds_median"]),
        )
        for row in summary
    )
    ablation_rows = read_csv(root / "ablations.csv")
    ablation = []
    for method in sorted({row["method"] for row in ablation_rows}):
        values = [
            float(row["speedup_geomean"])
            for row in ablation_rows
            if row["method"] == method
        ]
        ablation.append((method.replace("ablation:", ""), sum(math.log(max(value, 1e-9)) for value in values) / len(values)))
    per_program_rows = read_csv(root / "per_program.csv")
    per_program = sorted(
        (
            f'{row["program_id"]}: {_method_label(row)}',
            float(row["speedup_geomean"]),
        )
        for row in per_program_rows
    )
    family_rows = read_csv(root / "family.csv")
    generalization = sorted(
        (
            f'{row["family"]}: {_method_label(row)}',
            float(row["speedup_geomean"]),
        )
        for row in family_rows
    )
    outputs = [
        bar_chart(
            figures / "performance.svg",
            "Compiler method geometric-mean speedup over O0",
            performance,
            label="Geometric-mean speedup",
            color="#2e86de",
            minimum=0.0,
        ),
        bar_chart(
            figures / "size_reduction.svg",
            "Mean executable-size reduction relative to O0",
            size,
            label="Mean fractional size reduction",
            color="#27ae60",
            minimum=min(0.0, min(value for _, value in size)),
        ),
        bar_chart(
            figures / "compilation_time.svg",
            "Median candidate-generation compilation/search time",
            compilation,
            label="Generation compilation seconds",
            color="#8e44ad",
        ),
        budget_chart(summary, figures / "budget_performance.svg"),
        pareto_chart(read_csv(root / "pareto.csv"), figures / "pareto.svg"),
        training_chart(
            read_csv(root / "training_curves.csv"),
            figures / "training_curves.svg",
        ),
        bar_chart(
            figures / "ablations.svg",
            "Ablation geometric-mean log speedup",
            ablation,
            label="Mean log speedup",
            color="#d35400",
            minimum=min(0.0, min(value for _, value in ablation)),
        ),
        bar_chart(
            figures / "generalization.svg",
            "Workload-family generalization",
            generalization,
            label="Geometric-mean speedup",
            color="#16a085",
        ),
        bar_chart(
            figures / "per_program.svg",
            "Per-program runtime speedup",
            per_program,
            label="Geometric-mean speedup",
            color="#7f8c8d",
        ),
    ]
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", default="reports/revised")
    arguments = parser.parse_args()
    for path in generate(arguments.reports):
        print(path)


if __name__ == "__main__":
    main()
