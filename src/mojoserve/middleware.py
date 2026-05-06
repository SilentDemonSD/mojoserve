"""HTTP middleware."""

from __future__ import annotations

from time import perf_counter

from fastapi import FastAPI, Request


def install_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        started = perf_counter()
        response = await call_next(request)
        response.headers["x-mojoserve-process-ms"] = f"{(perf_counter() - started) * 1000:.3f}"
        return response

