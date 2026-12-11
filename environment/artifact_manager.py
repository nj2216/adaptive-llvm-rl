from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ArtifactManager:
    root: Path

    @classmethod
    def create(cls, root: str | Path) -> "ArtifactManager":
        path = Path(root).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return cls(path)

    def episode_directory(self, episode_id: str) -> Path:
        path = self.root / episode_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def copy_input(self, source: str | Path, episode_id: str) -> Path:
        destination = self.episode_directory(episode_id) / "step-000-input.bc"
        shutil.copy2(source, destination)
        return destination

    @staticmethod
    def write_json(path: str | Path, value: Mapping[str, Any]) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(output)
        return output

    @staticmethod
    def append_jsonl(path: str | Path, value: Mapping[str, Any]) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        record = dict(value)
        record.setdefault(
            "recorded_at", datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
