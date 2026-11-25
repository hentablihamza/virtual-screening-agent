"""Runtime configuration shared by the tools, the backends and the agent loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RuntimeConfig:
    """Everything the agent and its tools need to know about this run.

    Attributes:
        backend: ``local`` or ``slurm``.
        backend_kwargs: Extra keyword arguments for the backend constructor.
        batch_size: Compounds per batch; ``0`` leaves the backend default.
        max_compounds: Guardrail. The agent refuses to start when the input file
            holds more compounds than this.
        tool_timeout: Guardrail. Seconds a single tool call may take.
        max_tool_errors: Guardrail. How many failed tool calls are retried
            before the run is aborted.
        max_steps: Guardrail. Hard ceiling on agent loop iterations.
        job_poll_interval: Seconds between ``check_job_status`` polls.
        job_poll_timeout: Seconds to wait for a screening job to finish.
    """

    backend: str = "local"
    backend_kwargs: dict[str, Any] = field(default_factory=dict)
    batch_size: int = 0
    max_compounds: int = 250_000
    tool_timeout: float = 600.0
    max_tool_errors: int = 3
    max_steps: int = 12
    job_poll_interval: float = 2.0
    job_poll_timeout: float = 3600.0


_ACTIVE = RuntimeConfig()


def set_runtime_config(config: RuntimeConfig) -> RuntimeConfig:
    global _ACTIVE
    _ACTIVE = config
    return config


def get_runtime_config() -> RuntimeConfig:
    return _ACTIVE
