"""The four guardrails: compound cap, tool timeout, retry budget, refusal."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from vs_agent.agent import VSAgent
from vs_agent.config import RuntimeConfig
from vs_agent.guardrails import (
    CompoundLimitExceeded,
    ToolTimeout,
    TooManyToolErrors,
    call_with_timeout,
    count_compounds,
    enforce_compound_limit,
)
from vs_agent.llm import LLMResponse, MockLLM, ToolCall


def test_count_compounds_skips_header_and_blanks(tmp_path: Path):
    path = tmp_path / "x.smi"
    path.write_text("# comment\nsmiles id\nCCO a\n\nCCC b\n", encoding="utf-8")
    assert count_compounds(path) == 2


def test_compound_cap_allows_small_files(smi_file: Path):
    assert enforce_compound_limit(smi_file, max_compounds=50) == 10


def test_compound_cap_blocks_big_files(smi_file: Path):
    with pytest.raises(CompoundLimitExceeded, match="above the 3 cap"):
        enforce_compound_limit(smi_file, max_compounds=3)


def test_agent_refuses_oversized_input(smi_file: Path):
    agent = VSAgent(llm=MockLLM(), config=RuntimeConfig(max_compounds=2))
    with pytest.raises(CompoundLimitExceeded):
        agent.run(f"screen {smi_file} for drug-like compounds", input_path=str(smi_file))


def test_call_with_timeout_returns_fast_results():
    assert call_with_timeout(lambda x: x * 2, {"x": 21}, timeout=5.0) == 42


def test_call_with_timeout_raises_on_slow_tool():
    def slow_tool(seconds: float) -> str:
        time.sleep(seconds)
        return "done"

    started = time.time()
    with pytest.raises(ToolTimeout, match="exceeded the 0.2s timeout"):
        call_with_timeout(slow_tool, {"seconds": 10.0}, timeout=0.2)
    assert time.time() - started < 5.0  # the hung thread is abandoned, not joined


def test_tool_timeout_is_enforced_by_the_agent(smi_file: Path):
    def slow_tool(handle: str) -> dict:
        """A deliberately slow tool.

        Args:
            handle: ignored.
        """
        time.sleep(10)
        return {"handle": handle}

    class AlwaysSlow:
        name = "always-slow"

        def complete(self, messages, tool_schemas):
            return LLMResponse(tool_calls=[ToolCall(name="slow_tool", arguments={"handle": "x"})])

    agent = VSAgent(
        llm=AlwaysSlow(),
        config=RuntimeConfig(tool_timeout=0.2, max_tool_errors=1),
        tools=[slow_tool],
    )
    with pytest.raises(TooManyToolErrors):
        agent.run("do something slow")


def test_bounded_retries_abort_the_run():
    calls = {"n": 0}

    def broken_tool(handle: str) -> dict:
        """Always fails.

        Args:
            handle: ignored.
        """
        calls["n"] += 1
        raise RuntimeError("tool exploded")

    class AlwaysBroken:
        name = "always-broken"

        def complete(self, messages, tool_schemas):
            return LLMResponse(tool_calls=[ToolCall(name="broken_tool", arguments={"handle": "x"})])

    agent = VSAgent(
        llm=AlwaysBroken(), config=RuntimeConfig(max_tool_errors=3), tools=[broken_tool]
    )
    with pytest.raises(TooManyToolErrors, match="3 tool errors"):
        agent.run("call the broken tool")
    assert calls["n"] == 3  # retried, then aborted; never unbounded


def test_errors_are_reported_back_to_the_model_before_aborting():
    seen: list[str] = []

    def broken_tool(handle: str) -> dict:
        """Always fails.

        Args:
            handle: ignored.
        """
        raise RuntimeError("tool exploded")

    class Watcher:
        name = "watcher"

        def complete(self, messages, tool_schemas):
            seen.extend(m["content"] for m in messages if m["role"] == "tool")
            return LLMResponse(tool_calls=[ToolCall(name="broken_tool", arguments={"handle": "x"})])

    agent = VSAgent(llm=Watcher(), config=RuntimeConfig(max_tool_errors=2), tools=[broken_tool])
    with pytest.raises(TooManyToolErrors):
        agent.run("call the broken tool")
    assert any("ERROR: RuntimeError: tool exploded" in message for message in seen)


def test_unknown_tool_is_an_error_not_a_crash():
    class CallsNonsense:
        name = "nonsense"

        def complete(self, messages, tool_schemas):
            return LLMResponse(tool_calls=[ToolCall(name="dock_everything", arguments={})])

    agent = VSAgent(llm=CallsNonsense(), config=RuntimeConfig(max_tool_errors=1))
    with pytest.raises(TooManyToolErrors):
        agent.run("dock everything")


def test_refusal_path_calls_no_tools():
    agent = VSAgent(llm=MockLLM(), config=RuntimeConfig())
    result = agent.run("what is the melting point of aspirin?")
    assert result.status == "refused"
    assert result.refused
    assert result.tool_sequence == []
    assert result.final_text.startswith("REFUSE")


def test_step_ceiling_aborts_a_runaway_loop(smi_file: Path):
    def noop_tool(handle: str) -> dict:
        """Does nothing forever.

        Args:
            handle: ignored.
        """
        return {"handle": handle}

    class NeverStops:
        name = "never-stops"

        def complete(self, messages, tool_schemas):
            return LLMResponse(tool_calls=[ToolCall(name="noop_tool", arguments={"handle": "x"})])

    agent = VSAgent(llm=NeverStops(), config=RuntimeConfig(max_steps=4), tools=[noop_tool])
    result = agent.run("loop forever")
    assert result.status == "aborted"
    assert len(result.steps) == 4
