"""Backend protocol shared by Mojo, ONNX Runtime, and fallback adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol


class RuntimeBackend(Protocol):
    name: str

    def load(self, model_path: Path) -> None:
        """Load model artifacts into the runtime."""

    def predict(self, payload: Any) -> Any:
        """Run inference and return a JSON-compatible result."""

