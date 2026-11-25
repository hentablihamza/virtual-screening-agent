"""The agent loop: plan with an LLM, call tools, enforce the guardrails."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from vs_agent.config import RuntimeConfig, get_runtime_config
from vs_agent.guardrails import (
    CompoundLimitExceeded,
    RequestRefused,
    TooManyToolErrors,
    call_with_timeout,
    enforce_compound_limit,
)
from vs_agent.llm import SYSTEM_PROMPT, LLMClient, MockLLM
from vs_agent.registry import build_schemas
from vs_agent.tools import ALL_TOOLS


@dataclass
class StepRecord:
    """One tool call and what came back."""

    tool: str
    arguments: dict[str, Any]
    ok: bool
    result: Any = None
    error: str = ""
    seconds: float = 0.0


@dataclass
class AgentResult:
    """The outcome of one agent run."""

    request: str
    status: str = "completed"  # completed | refused | aborted
    steps: list[StepRecord] = field(default_factory=list)
    final_text: str = ""
    outputs: list[str] = field(default_factory=list)
    n_compounds_input: int | None = None

    @property
    def tool_sequence(self) -> list[str]:
        """The tools that ran successfully, in order."""
        return [step.tool for step in self.steps if step.ok]

    @property
    def attempted_sequence(self) -> list[str]:
        return [step.tool for step in self.steps]

    @property
    def refused(self) -> bool:
        return self.status == "refused"

    def summary(self) -> str:
        return (
            f"status={self.status} tools={' -> '.join(self.tool_sequence) or 'none'} "
            f"outputs={', '.join(self.outputs) or 'none'}"
        )


class VSAgent:
    """A tool-calling agent that plans and runs virtual screening workflows.

    Args:
        llm: Any object with a ``complete(messages, tool_schemas)`` method; use
            :class:`vs_agent.llm.MockLLM` to run offline.
        config: Guardrail and backend settings for the run.
        tools: Tool functions to expose; defaults to every tool in
            :mod:`vs_agent.tools`.
        on_event: Optional callback for progress lines, e.g. ``print``.
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        config: RuntimeConfig | None = None,
        tools: list[Callable[..., Any]] | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.llm = llm or MockLLM()
        self.config = config or get_runtime_config()
        self.tools = {fn.__name__: fn for fn in (tools or ALL_TOOLS)}
        self.schemas = build_schemas(tools or ALL_TOOLS)
        self.on_event = on_event or (lambda _msg: None)

    # ------------------------------------------------------------------ #

    def run(self, request: str, input_path: str | None = None) -> AgentResult:
        """Plan and execute ``request``, returning the full run record."""
        result = AgentResult(request=request)

        if input_path:
            result.n_compounds_input = enforce_compound_limit(input_path, self.config.max_compounds)
            self.on_event(
                f"guardrail: {result.n_compounds_input} compounds in {input_path}, "
                f"cap {self.config.max_compounds}"
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": request},
        ]
        errors = 0

        for step_number in range(1, self.config.max_steps + 1):
            response = self.llm.complete(messages, self.schemas)

            if not response.tool_calls:
                result.final_text = response.text
                result.status = "refused" if response.is_refusal else "completed"
                if result.status == "refused":
                    self.on_event(f"refused: {response.text.strip()}")
                break

            messages.append(
                {"role": "assistant", "content": response.text, "tool_calls": response.tool_calls}
            )

            for call in response.tool_calls:
                self.on_event(f"[{step_number}] {call.name}({_fmt_args(call.arguments)})")
                step = self._execute(call)
                result.steps.append(step)
                if step.ok:
                    if call.name == "write_results" and isinstance(step.result, dict):
                        result.outputs.append(str(step.result.get("output_path")))
                    messages.append(
                        {
                            "role": "tool",
                            "name": call.name,
                            "call_id": call.call_id,
                            "ok": True,
                            "result": step.result,
                            "content": json.dumps(step.result, default=str),
                        }
                    )
                    self.on_event(f"    ok  {_fmt_result(step.result)} ({step.seconds:.2f}s)")
                else:
                    errors += 1
                    self.on_event(
                        f"    err {step.error} (error {errors}/{self.config.max_tool_errors})"
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "name": call.name,
                            "call_id": call.call_id,
                            "ok": False,
                            "result": {"error": step.error},
                            "content": f"ERROR: {step.error}. Fix the arguments and try again.",
                        }
                    )
                    if errors >= self.config.max_tool_errors:
                        result.status = "aborted"
                        result.final_text = (
                            f"Aborted after {errors} tool errors; last error: {step.error}"
                        )
                        raise TooManyToolErrors(result.final_text)
        else:
            result.status = "aborted"
            result.final_text = f"Aborted: hit the {self.config.max_steps}-step ceiling."
            self.on_event(result.final_text)

        return result

    # ------------------------------------------------------------------ #

    def _execute(self, call) -> StepRecord:
        started = time.time()
        fn = self.tools.get(call.name)
        if fn is None:
            return StepRecord(
                tool=call.name,
                arguments=call.arguments,
                ok=False,
                error=f"unknown tool '{call.name}'; available: {sorted(self.tools)}",
                seconds=0.0,
            )
        try:
            value = call_with_timeout(fn, dict(call.arguments), self.config.tool_timeout)
        except Exception as exc:  # noqa: BLE001 - surfaced back to the model
            return StepRecord(
                tool=call.name,
                arguments=call.arguments,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                seconds=round(time.time() - started, 3),
            )
        return StepRecord(
            tool=call.name,
            arguments=call.arguments,
            ok=True,
            result=value,
            seconds=round(time.time() - started, 3),
        )


def _fmt_args(arguments: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in arguments.items())


def _fmt_result(result: Any) -> str:
    if isinstance(result, dict):
        keys = (
            "handle",
            "n_valid",
            "n_compounds",
            "n_passed",
            "n_selected",
            "n_rows",
            "output_path",
        )
        shown = {k: result[k] for k in keys if k in result}
        return ", ".join(f"{k}={v}" for k, v in shown.items()) or "done"
    return str(result)


__all__ = [
    "AgentResult",
    "CompoundLimitExceeded",
    "RequestRefused",
    "StepRecord",
    "TooManyToolErrors",
    "VSAgent",
]
