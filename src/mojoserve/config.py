"""Configuration objects for CLI, HTTP, and local inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


BackendName = Literal["auto", "mojo", "onnxruntime", "python"]


@dataclass(slots=True)
class MojoServeConfig:
    model_path: Path
    host: str = "127.0.0.1"
    port: int = 8000
    backend: BackendName = "auto"
    max_batch_size: int = 8
    batch_timeout_ms: float = 2.0
    workers: int = 1
    log_level: str = "info"
    enable_profiling: bool = False

    @classmethod
    def from_model(
        cls,
        model_path: str | Path,
        *,
        backend: BackendName = "auto",
        host: str = "127.0.0.1",
        port: int = 8000,
        max_batch_size: int = 8,
        batch_timeout_ms: float = 2.0,
        workers: int = 1,
        log_level: str = "info",
        enable_profiling: bool = False,
    ) -> "MojoServeConfig":
        return cls(
            model_path=Path(model_path),
            backend=backend,
            host=host,
            port=port,
            max_batch_size=max_batch_size,
            batch_timeout_ms=batch_timeout_ms,
            workers=workers,
            log_level=log_level,
            enable_profiling=enable_profiling,
        )

    def validate_runtime(self) -> None:
        if self.max_batch_size < 1:
            msg = "max_batch_size must be >= 1"
            raise ValueError(msg)
        if self.batch_timeout_ms < 0:
            msg = "batch_timeout_ms must be >= 0"
            raise ValueError(msg)
        if self.workers < 1:
            msg = "workers must be >= 1"
            raise ValueError(msg)

