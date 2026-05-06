"""ONNX Runtime adapter used while the Mojo ONNX path matures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mojoserve.exceptions import BackendUnavailableError, ModelLoadError


class ONNXRuntimeBackend:
    name = "onnxruntime"

    def __init__(self) -> None:
        self._session: Any | None = None

    def load(self, model_path: Path) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            msg = "Install mojoserve[onnx] to use the ONNX Runtime backend."
            raise BackendUnavailableError(msg) from exc

        try:
            self._np = np
            self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        except Exception as exc:
            msg = f"Failed to load ONNX model: {model_path}"
            raise ModelLoadError(msg) from exc

    def predict(self, payload: Any) -> Any:
        if self._session is None:
            msg = "ONNX Runtime backend is not loaded."
            raise RuntimeError(msg)

        input_meta = self._session.get_inputs()[0]
        input_name = input_meta.name
        data = payload["input"] if isinstance(payload, dict) and "input" in payload else payload
        arr = self._np.asarray(data, dtype=self._np.float32)
        outputs = self._session.run(None, {input_name: arr})
        return [output.tolist() for output in outputs]

