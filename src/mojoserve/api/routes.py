"""Prediction routes."""

from __future__ import annotations

from fastapi import APIRouter

from mojoserve.api.dependencies import InferenceServerDependency
from mojoserve.schema import PredictRequest, PredictResponse

router = APIRouter(tags=["inference"])


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, server: InferenceServerDependency) -> dict:
    return server.predict(request.model_dump())

