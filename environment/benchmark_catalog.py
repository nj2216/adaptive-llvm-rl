from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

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
    workload_description: str = ""
    input_scale: str = ""
    arithmetic_domain: str = ""


class BenchmarkCatalog:
    EXPECTED_SPLIT_COUNTS = {
        "train": 10,
        "validation": 4,
        "test": 6,
        "external": 2,
    }

    def __init__(self, manifest_path: str | Path) -> None:
        path = Path(manifest_path).resolve()
        with path.open("r", encoding="utf-8") as stream:
            values: dict[str, Any] = yaml.safe_load(stream)
        if not isinstance(values, dict) or not isinstance(values.get("programs"), list):
            raise ValueError("Benchmark manifest must define a 'programs' list")
        defaults = values.get("defaults", {})
        self.warmup_runs = int(defaults.get("warmup_runs", 1))
        self.timed_runs = int(defaults.get("timed_runs", 3))
        self.timeout_seconds = float(defaults.get("timeout_seconds", 10))
        self._root = path.parent.parent
        self.programs = tuple(self._parse_program(value) for value in values["programs"])
        self._by_id = {program.program_id: program for program in self.programs}
        if len(self._by_id) != len(self.programs):
            raise ValueError("Benchmark program identifiers must be unique")
        self._validate_source_uniqueness()
        self._validate_split_counts(values.get("expected_split_counts"))

    def _parse_program(self, value: dict[str, Any]) -> BenchmarkSpec:
        if not isinstance(value, dict):
            raise ValueError("Every benchmark program must be a mapping")
        source_values = value.get("sources")
        if source_values is None:
            source_values = [value["source"]]
        if not isinstance(source_values, list) or not source_values:
            raise ValueError(f"Benchmark {value.get('id', '<missing>')} has no sources")
        sources = tuple(self._resolve_path(str(item)) for item in source_values)
        if len(set(sources)) != len(sources):
            raise ValueError(
                f"Benchmark {value.get('id', '<missing>')} repeats a source file"
            )
        program_id = str(value.get("id", "")).strip()
        if not program_id:
            raise ValueError("Benchmark program identifiers must be nonempty")
        return BenchmarkSpec(
            program_id=program_id,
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
            workload_description=self._required_metadata(
                value, "workload_description", program_id
            ),
            input_scale=self._required_metadata(value, "input_scale", program_id),
            arithmetic_domain=self._required_metadata(
                value, "arithmetic_domain", program_id
            ),
        )

    def _resolve_path(self, value: str) -> Path:
        path = Path(value)
        path = path if path.is_absolute() else self._root / path
        return path.resolve()

    @staticmethod
    def _required_metadata(
        value: Mapping[str, Any], field: str, program_id: str
    ) -> str:
        metadata = str(value.get(field, "")).strip()
        if not metadata:
            raise ValueError(f"Benchmark {program_id} requires {field} metadata")
        return metadata

    def _validate_source_uniqueness(self) -> None:
        owners: dict[Path, str] = {}
        for program in self.programs:
            for source in program.sources:
                previous = owners.get(source)
                if previous is not None:
                    raise ValueError(
                        f"Benchmark source {source} is shared by "
                        f"{previous} and {program.program_id}"
                    )
                owners[source] = program.program_id

    def _validate_split_counts(self, configured: Any) -> None:
        if configured is None:
            configured = self.EXPECTED_SPLIT_COUNTS
        if not isinstance(configured, Mapping):
            raise ValueError("expected_split_counts must be a mapping")
        try:
            expected = {str(split): int(count) for split, count in configured.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("expected_split_counts values must be integers") from exc
        expected_program_splits = self.EXPECTED_SPLIT_COUNTS
        if expected != expected_program_splits:
            raise ValueError(
                f"expected_split_counts must be {expected_program_splits}"
            )
        actual = Counter(program.split for program in self.programs)
        missing_or_extra = set(actual) ^ set(expected)
        if missing_or_extra:
            raise ValueError(
                f"Benchmark splits must match {expected}; observed {dict(actual)}"
            )
        for split, count in expected.items():
            if actual[split] != count:
                raise ValueError(
                    f"Benchmark split {split!r} must contain {count} programs; "
                    f"found {actual[split]}"
                )

    def get(self, program_id: str) -> BenchmarkSpec:
        try:
            return self._by_id[program_id]
        except KeyError as exc:
            raise KeyError(f"Unknown benchmark program: {program_id}") from exc

    def for_split(self, split: str) -> tuple[BenchmarkSpec, ...]:
        return tuple(program for program in self.programs if program.split == split)
