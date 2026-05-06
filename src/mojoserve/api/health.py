"""Health routes."""

from __future__ import annotations

from fastapi import APIRouter

from mojoserve.api.dependencies import InferenceServerDependency
from mojoserve.schema import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(server: InferenceServerDependency) -> HealthResponse:
    return HealthResponse(
        status="ok",
        backend=server.backend.name,
        model_path=str(server.config.model_path),
    )

