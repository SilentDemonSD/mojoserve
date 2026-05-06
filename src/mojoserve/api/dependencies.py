"""FastAPI dependency wiring."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from mojoserve.inference import InferenceServer


def get_server(request: Request) -> InferenceServer:
    return request.app.state.inference_server


InferenceServerDependency = Annotated[InferenceServer, Depends(get_server)]

