"""Application lifecycle construction."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from mojoserve.config import MojoServeConfig
from mojoserve.inference import InferenceServer


def lifespan_for(config: MojoServeConfig):
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.inference_server = InferenceServer.from_model(
            config.model_path,
            backend=config.backend,
            max_batch_size=config.max_batch_size,
            batch_timeout_ms=config.batch_timeout_ms,
        )
        yield

    return lifespan

