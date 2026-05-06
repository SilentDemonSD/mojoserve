"""Public local inference facade."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from mojoserve.config import BackendName, MojoServeConfig
from mojoserve.exceptions import BackendUnavailableError, InferenceError
from mojoserve.schema import PredictResponse
from mojoserve.wrappers.base import RuntimeBackend
from mojoserve.wrappers.mojo_backend import MojoBackend
from mojoserve.wrappers.onnxruntime_backend import ONNXRuntimeBackend
from mojoserve.wrappers.python_backend import PythonFallbackBackend


class InferenceServer:
    """Simple public API hiding runtime selection and latency measurement."""

    def __init__(self, config: MojoServeConfig, backend: RuntimeBackend) -> None:
        self.config = config
        self.backend = backend

    @classmethod
    def from_model(
        cls,
        model_path: str | Path,
        *,
        backend: BackendName = "auto",
        max_batch_size: int = 8,
        batch_timeout_ms: float = 2.0,
    ) -> "InferenceServer":
        config = MojoServeConfig.from_model(
            model_path,
            backend=backend,
            max_batch_size=max_batch_size,
            batch_timeout_ms=batch_timeout_ms,
        )
        config.validate_runtime()
        runtime = _load_backend(config)
        return cls(config=config, backend=runtime)

    def predict(self, payload: Any) -> dict[str, Any]:
        started = perf_counter()
        try:
            output = self.backend.predict(payload)
        except Exception as exc:
            msg = "Inference execution failed."
            raise InferenceError(msg) from exc
        latency_ms = (perf_counter() - started) * 1000
        response = PredictResponse(
            output=output,
            latency_ms=latency_ms,
            backend=self.backend.name,
            request_id=payload.get("request_id") if isinstance(payload, dict) else None,
        )
        return response.model_dump()


def _load_backend(config: MojoServeConfig) -> RuntimeBackend:
    if config.backend == "mojo":
        backend = MojoBackend()
        backend.load(config.model_path)
        return backend
    if config.backend == "onnxruntime":
        backend = ONNXRuntimeBackend()
        backend.load(config.model_path)
        return backend
    if config.backend == "python":
        backend = PythonFallbackBackend()
        backend.load(config.model_path)
        return backend

    candidates: list[RuntimeBackend] = [MojoBackend()]
    if config.model_path.suffix.lower() == ".onnx":
        candidates.append(ONNXRuntimeBackend())
    candidates.append(PythonFallbackBackend())

    for backend in candidates:
        try:
            backend.load(config.model_path)
        except BackendUnavailableError:
            continue
        return backend

    fallback = PythonFallbackBackend()
    fallback.load(config.model_path)
    return fallback
