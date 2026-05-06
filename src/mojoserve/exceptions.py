"""MojoServe exception hierarchy."""


class MojoServeError(Exception):
    """Base exception for all MojoServe failures."""


class ModelLoadError(MojoServeError):
    """Raised when a model cannot be loaded by the runtime."""


class InferenceError(MojoServeError):
    """Raised when runtime inference fails."""


class BackendUnavailableError(MojoServeError):
    """Raised when the requested execution backend is unavailable."""

