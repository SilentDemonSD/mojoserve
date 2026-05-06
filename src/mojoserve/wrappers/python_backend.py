"""Development fallback backend.

This backend exists so CLI, HTTP, and tests can run before the Mojo extension is
compiled. It is not the production execution path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class PythonFallbackBackend:
    name = "python"

    def __init__(self) -> None:
        self.model_path: Path | None = None

    def load(self, model_path: Path) -> None:
        self.model_path = model_path

    def predict(self, payload: Any) -> Any:
        return payload

