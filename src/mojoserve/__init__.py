"""Public Python facade for MojoServe."""

from mojoserve.config import MojoServeConfig
from mojoserve.inference import InferenceServer

__all__ = ["InferenceServer", "MojoServeConfig"]
__version__ = "0.1.0"

