"""Execution backends for the batched scoring step."""

from vs_agent.backends.base import BATCH_COLUMNS, Backend, iter_batches
from vs_agent.backends.local import LocalBackend
from vs_agent.backends.slurm import SlurmBackend

BACKENDS = {"local": LocalBackend, "slurm": SlurmBackend}


def get_backend(name: str, **kwargs) -> Backend:
    """Instantiate a backend by name (``local`` or ``slurm``)."""
    if name not in BACKENDS:
        raise KeyError(f"unknown backend '{name}'; available: {sorted(BACKENDS)}")
    return BACKENDS[name](**kwargs)


__all__ = [
    "BACKENDS",
    "BATCH_COLUMNS",
    "Backend",
    "LocalBackend",
    "SlurmBackend",
    "get_backend",
    "iter_batches",
]
