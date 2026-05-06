"""Python wrapper for the future Mojo extension module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mojoserve.exceptions import BackendUnavailableError


class MojoBackend:
    name = "mojo"

    def __init__(self) -> None:
        self._engine: Any | None = None

    def load(self, model_path: Path) -> None:
        try:
            import mojo.importer  # noqa: F401
            import mojoserve_native
        except ImportError as exc:
            msg = (
                "Mojo backend is not built yet. Use backend='onnxruntime' for ONNX "
                "MVP execution or backend='python' for contract tests."
            )
            raise BackendUnavailableError(msg) from exc

        self._engine = mojoserve_native.Engine(str(model_path))

    def predict(self, payload: Any) -> Any:
        if self._engine is None:
            msg = "Mojo backend is not loaded."
            raise RuntimeError(msg)
        return self._engine.predict(payload)

