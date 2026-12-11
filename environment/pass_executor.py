from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import CompilerConfig


@dataclass(frozen=True)
class PassExecution:
    success: bool
    action: str
    pipeline: str
    input_path: str
    output_path: str
    elapsed_seconds: float
    verifier_success: bool
    changed: bool | None
    optimization_remark_count: int
    return_code: int | None
    stderr: str
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class PassExecutor:
    """Apply exactly one configured New Pass Manager action to a bitcode file."""

    def __init__(self, config: CompilerConfig) -> None:
        self.config = config
        self.opt = config.llvm_path("opt")
        self.timeout = float(config.llvm.get("timeout_seconds", 15))

    @staticmethod
    def _digest(path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        return hasher.hexdigest()

    def execute(
        self,
        input_path: str | Path,
        action: str,
        output_path: str | Path,
        *,
        metadata_path: str | Path | None = None,
    ) -> PassExecution:
        source = Path(input_path).resolve()
        destination = Path(output_path).resolve()
        pipeline = self.config.action_pipeline(action)
        if pipeline is None:
            raise ValueError("The STOP action cannot be executed as an LLVM pass")
        if not source.is_file():
            raise FileNotFoundError(f"Input bitcode does not exist: {source}")
        if source == destination:
            raise ValueError("Pass executor requires distinct input and output paths")

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.unlink(missing_ok=True)
        remarks_path = destination.with_suffix(destination.suffix + ".remarks.yaml")
        remarks_path.unlink(missing_ok=True)
        started = time.perf_counter()
        return_code: int | None = None
        verifier_success = False
        stderr = ""
        error: str | None = None
        try:
            process = subprocess.run(
                [
                    str(self.opt),
                    f"-passes={pipeline}",
                    f"-pass-remarks-output={remarks_path}",
                    "-pass-remarks-format=yaml",
                    "-verify-each",
                    str(source),
                    "-o",
                    str(destination),
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
            return_code = process.returncode
            stderr = process.stderr
            if process.returncode != 0:
                error = f"opt exited with status {process.returncode}"
            elif not destination.is_file():
                error = "opt succeeded but produced no output bitcode"
            else:
                verifier = subprocess.run(
                    [
                        str(self.opt),
                        "-passes=verify",
                        str(destination),
                        "-disable-output",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    check=False,
                )
                verifier_success = verifier.returncode == 0
                if not verifier_success:
                    error = "LLVM verifier rejected transformed bitcode"
                    stderr = verifier.stderr or stderr
        except subprocess.TimeoutExpired as exc:
            error = f"pass timed out after {self.timeout:g} seconds"
            stderr = (exc.stderr or b"").decode(errors="replace")
        except OSError as exc:
            error = f"failed to start opt: {exc}"

        elapsed = time.perf_counter() - started
        changed: bool | None = None
        optimization_remark_count = 0
        if remarks_path.is_file():
            try:
                optimization_remark_count = sum(
                    1
                    for document in yaml.load_all(
                        remarks_path.read_text(encoding="utf-8"),
                        Loader=yaml.BaseLoader,
                    )
                    if isinstance(document, dict)
                )
            except yaml.YAMLError:
                stderr += "\nunparseable optimization remarks"
        if destination.is_file() and source.is_file():
            changed = self._digest(source) != self._digest(destination)
        result = PassExecution(
            success=error is None and verifier_success,
            action=action,
            pipeline=pipeline,
            input_path=str(source),
            output_path=str(destination),
            elapsed_seconds=elapsed,
            verifier_success=verifier_success,
            changed=changed,
            optimization_remark_count=optimization_remark_count,
            return_code=return_code,
            stderr=stderr,
            error=error,
        )
        if metadata_path is not None:
            record = Path(metadata_path)
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text(
                json.dumps(result.as_dict(), indent=2) + "\n", encoding="utf-8"
            )
        return result
