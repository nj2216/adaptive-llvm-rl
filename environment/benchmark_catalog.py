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
        self._root = path.parent.parent
        self.programs = tuple(self._parse_program(value) for value in values["programs"])
        self._by_id = {program.program_id: program for program in self.programs}
        if len(self._by_id) != len(self.programs):
            raise ValueError("Benchmark program identifiers must be unique")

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
