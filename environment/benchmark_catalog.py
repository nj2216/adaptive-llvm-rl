from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class BenchmarkSpec:
    program_id: str
    source: Path
    sources: tuple[Path, ...]
    family: str
    workload_family: str
    input_size: str = "unspecified"
    description: str = "unspecified"
    arithmetic_type: str = "unknown"
    arguments: tuple[str, ...] = ()
    stdin: str = ""
    split: str | None = None
    include_dirs: tuple[Path, ...] = ()
    defines: tuple[str, ...] = ()
    libraries: tuple[str, ...] = ()


class BenchmarkCatalog:
    def __init__(self, manifest_path: str | Path) -> None:
        path = Path(manifest_path).resolve()
        with path.open("r", encoding="utf-8") as stream:
            values: dict[str, Any] = yaml.safe_load(stream)
        defaults = values.get("defaults", {})
        self.warmup_runs = int(defaults.get("warmup_runs", 1))
        self.timed_runs = int(defaults.get("timed_runs", 3))
        self.timeout_seconds = float(defaults.get("timeout_seconds", 10))
        self._workload_family_by_program: dict[str, str] = {}
        for family, program_ids in values.get("workload_families", {}).items():
            for program_id in program_ids:
                program_id = str(program_id)
                if program_id in self._workload_family_by_program:
                    raise ValueError(
                        f"Benchmark {program_id} belongs to multiple workload families"
                    )
                self._workload_family_by_program[program_id] = str(family)
        self._root = path.parent.parent
        self.programs = tuple(self._parse_program(value) for value in values["programs"])
        self._by_id = {program.program_id: program for program in self.programs}
        if len(self._by_id) != len(self.programs):
            raise ValueError("Benchmark program identifiers must be unique")
        unknown_family_programs = set(self._workload_family_by_program) - set(
            self._by_id
        )
        if unknown_family_programs:
            raise ValueError(
                "Unknown benchmark(s) in workload families: "
                + ", ".join(sorted(unknown_family_programs))
            )
        primary_sources: dict[Path, str] = {}
        for program in self.programs:
            previous = primary_sources.get(program.source.resolve())
            if previous is not None:
                raise ValueError(
                    f"Programs {previous} and {program.program_id} share primary source "
                    f"{program.source}"
                )
            primary_sources[program.source.resolve()] = program.program_id

    def _parse_program(self, value: dict[str, Any]) -> BenchmarkSpec:
        source_values = value.get("sources")
        if source_values is None:
            source_values = [value["source"]]
        sources = tuple(self._resolve_path(str(item)) for item in source_values)
        return BenchmarkSpec(
            program_id=str(value["id"]),
            source=sources[0],
            sources=sources,
            family=str(value.get("family", "local")),
            workload_family=self._workload_family_by_program.get(
                str(value["id"]), str(value.get("family", "local"))
            ),
            input_size=str(value.get("input_size", "unspecified")),
            description=str(value.get("description", "unspecified")),
            arithmetic_type=str(value.get("arithmetic_type", "unknown")),
            arguments=tuple(str(item) for item in value.get("arguments", [])),
            stdin=str(value.get("stdin", "")),
            split=str(value["split"]) if "split" in value else None,
            include_dirs=tuple(
                self._resolve_path(str(item)) for item in value.get("include_dirs", [])
            ),
            defines=tuple(str(item) for item in value.get("defines", [])),
            libraries=tuple(str(item) for item in value.get("libraries", [])),
        )

    def _resolve_path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self._root / path

    def get(self, program_id: str) -> BenchmarkSpec:
        try:
            return self._by_id[program_id]
        except KeyError as exc:
            raise KeyError(f"Unknown benchmark program: {program_id}") from exc

    def for_split(self, split: str) -> tuple[BenchmarkSpec, ...]:
        return tuple(program for program in self.programs if program.split == split)

    def for_workload_family(self, family: str) -> tuple[BenchmarkSpec, ...]:
        return tuple(
            program
            for program in self.programs
            if program.workload_family == family
        )

    def workload_families(self) -> tuple[str, ...]:
        return tuple(sorted({program.workload_family for program in self.programs}))
