"""FastAPI app factory."""

from __future__ import annotations

from fastapi import FastAPI

from mojoserve.api.health import router as health_router
from mojoserve.api.routes import router as inference_router
from mojoserve.config import MojoServeConfig
from mojoserve.lifecycle import lifespan_for
from mojoserve.middleware import install_middleware


def create_app(config: MojoServeConfig) -> FastAPI:
    app = FastAPI(
        title="MojoServe",
        version="0.1.0",
        description="High-performance AI inference engine powered by Mojo.",
        lifespan=lifespan_for(config),
    )
    install_middleware(app)
    app.include_router(health_router)
    app.include_router(inference_router)
    return app

