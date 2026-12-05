"""Errors that callers can distinguish."""
from __future__ import annotations


class LocalLLMError(RuntimeError):
    """Base class."""


class ResourceUnavailable(LocalLLMError):
    """No usable backend: GPU manager down, no GPU, or no capacity."""


class ResourceBusy(LocalLLMError):
    """GPU capacity is currently reserved by a non-preemptible job."""


class Preempted(LocalLLMError):
    """The model was unloaded while the request was running."""


class BackendError(LocalLLMError):
    """LM Studio returned an error or an invalid response."""


class UnsupportedFeature(LocalLLMError):
    """The backend does not support the requested parameter."""


class Cancelled(LocalLLMError):
    """The caller cancelled the request."""
