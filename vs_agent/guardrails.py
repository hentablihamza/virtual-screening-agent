"""Guardrails: the limits that keep an autonomous loop from doing damage.

Four of them:

* **Compound cap** - the input file is counted before any work starts and the
  run is refused when it is larger than ``max_compounds``.
* **Per-tool timeout** - every tool call runs in a worker thread and is given up
  on after ``tool_timeout`` seconds.
* **Bounded retries** - a failing tool is retried, and the whole run aborts once
  ``max_tool_errors`` failures have accumulated.
* **Refusal path** - a request that no tool can serve ends in a refusal instead
  of a best guess.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any


class GuardrailError(RuntimeError):
    """Raised when a guardrail stops the run."""


class CompoundLimitExceeded(GuardrailError):
    """The input file holds more compounds than the configured cap."""


class ToolTimeout(GuardrailError):
    """A single tool call took longer than the configured timeout."""


class TooManyToolErrors(GuardrailError):
    """Tool calls failed more often than the configured retry budget allows."""


class RequestRefused(GuardrailError):
    """No tool can serve the request."""


def count_compounds(path: str | Path) -> int:
    """Cheaply count the compound lines in a ``.smi`` or ``.csv`` file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"compound file not found: {path}")
    n = 0
    first_content_line = True
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if first_content_line:
                first_content_line = False
                token = line.lower().replace(",", " ").split()[0]
                if token in {"smiles", "smi"}:  # a header row, not a compound
                    continue
            n += 1
    return n


def enforce_compound_limit(path: str | Path, max_compounds: int) -> int:
    """Raise :class:`CompoundLimitExceeded` when ``path`` is too big."""
    n = count_compounds(path)
    if n > max_compounds:
        raise CompoundLimitExceeded(
            f"{path} holds {n} compounds, above the {max_compounds} cap for this run; "
            "raise --max-compounds or pre-split the library"
        )
    return n


def call_with_timeout(fn: Callable[..., Any], kwargs: dict[str, Any], timeout: float) -> Any:
    """Run ``fn(**kwargs)`` in a worker thread, raising :class:`ToolTimeout`.

    The worker thread is abandoned rather than joined on timeout, so a tool that
    hangs cannot also hang the agent.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn, **kwargs)
    try:
        result = future.result(timeout=timeout)
    except FuturesTimeout as exc:
        future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise ToolTimeout(
            f"tool '{getattr(fn, '__name__', fn)}' exceeded the {timeout}s timeout"
        ) from exc
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return result
