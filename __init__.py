from .base import ChatBackend, Completion, Message
from .mock import SimulatedBackend

__all__ = ["ChatBackend", "Completion", "Message", "SimulatedBackend", "make_backend"]


def make_backend(kind: str, **kwargs) -> ChatBackend:
    """Build a backend by name: 'llamacpp' (needs model_path), 'server', or 'simulated'."""
    if kind == "llamacpp":
        from .llamacpp import LlamaCppBackend

        return LlamaCppBackend(**kwargs)
    if kind == "server":
        from .server import ServerBackend

        return ServerBackend(**kwargs)
    if kind == "simulated":
        return SimulatedBackend(**kwargs)
    raise ValueError(f"Unknown backend: {kind}")
