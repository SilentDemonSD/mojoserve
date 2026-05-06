"""Pydantic schemas for public HTTP contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    input: Any = Field(description="Model input payload. MVP accepts JSON-compatible tensors.")
    request_id: str | None = None


class PredictResponse(BaseModel):
    output: Any
    latency_ms: float
    backend: str
    request_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_path: str


class BenchmarkResult(BaseModel):
    requests: int
    concurrency: int
    mean_latency_ms: float
    p95_latency_ms: float
    throughput_rps: float
    backend: str

