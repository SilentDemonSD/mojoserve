"""Minimal HTTP client for examples and smoke tests."""

from __future__ import annotations

from typing import Any

import httpx


class MojoServeClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000") -> None:
        self.base_url = base_url.rstrip("/")

    def predict(self, payload: Any, timeout: float = 30.0) -> dict[str, Any]:
        response = httpx.post(f"{self.base_url}/predict", json={"input": payload}, timeout=timeout)
        response.raise_for_status()
        return response.json()

