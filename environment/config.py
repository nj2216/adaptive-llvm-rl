from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class CompilerConfig:
    root: Path
    values: Mapping[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> "CompilerConfig":
        config_path = Path(path).resolve()
        with config_path.open("r", encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
        if not isinstance(values, Mapping):
            raise ValueError(f"Configuration {config_path} must contain a mapping")
        return cls(root=config_path.parent.parent, values=values)

    @property
    def llvm(self) -> Mapping[str, Any]:
        section = self.values.get("llvm")
        if not isinstance(section, Mapping):
            raise ValueError("Missing 'llvm' configuration section")
        return section

    @property
    def actions(self) -> tuple[Mapping[str, Any], ...]:
        actions = self.values.get("actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError("Configuration must define a non-empty action list")
        return tuple(actions)

    def llvm_path(self, name: str) -> Path:
        bin_dir = Path(os.path.expandvars(str(self.llvm["bin_dir"])))
        candidate = bin_dir / name
        if candidate.is_file():
            return candidate
        candidate = bin_dir / f"{name}-18"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"LLVM tool '{name}' not found in {bin_dir}")

    def feature_plugin_path(self) -> Path:
        path = Path(str(self.llvm["feature_plugin"]))
        return path if path.is_absolute() else self.root / path

    def action_pipeline(self, action_name: str) -> str | None:
        for action in self.actions:
            if action.get("name") == action_name:
                pipeline = action.get("pipeline")
                return None if pipeline is None else str(pipeline)
        raise KeyError(f"Unknown LLVM action: {action_name}")
