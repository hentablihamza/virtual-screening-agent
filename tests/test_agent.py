"""The agent loop, the mock planner and the LangGraph version."""

from __future__ import annotations

from pathlib import Path

import pytest

from vs_agent.agent import VSAgent
from vs_agent.config import RuntimeConfig
from vs_agent.llm import MockLLM, build_client
from vs_agent.workspace import get_workspace


def test_mock_planner_plans_from_keywords():
    mock = MockLLM()
    assert mock.plan("screen library.smi and give me 10 diverse compounds") == [
        "load_smiles",
        "score_compounds",
        "cluster_diverse",
    ]
    assert mock.plan("tell me a joke") == []


def test_agent_runs_a_full_pipeline(smi_file: Path):
    agent = VSAgent(llm=MockLLM(), config=RuntimeConfig(max_compounds=1000))
    result = agent.run(f"screen {smi_file} for drug-like compounds, rank them, pick 5 diverse hits")
    assert result.status == "completed"
    assert result.tool_sequence == [
        "load_smiles",
        "filter_druglike",
        "score_compounds",
        "cluster_diverse",
    ]
    assert all(step.ok for step in result.steps)


def test_agent_threads_handles_between_tools(smi_file: Path):
    agent = VSAgent(llm=MockLLM(), config=RuntimeConfig(max_compounds=1000))
    result = agent.run(f"rank the compounds in {smi_file} and pick 3 diverse ones")
    handles = [step.result["handle"] for step in result.steps]
    assert len(set(handles)) == len(handles)  # each step makes a new table
    for step, previous in zip(result.steps[1:], handles, strict=False):
        assert step.arguments["handle"] == previous


def test_agent_writes_requested_output(smi_file: Path, tmp_path: Path):
    out = tmp_path / "hits.csv"
    agent = VSAgent(llm=MockLLM(), config=RuntimeConfig(max_compounds=1000))
    result = agent.run(f"score {smi_file} and write the table to {out}")
    assert result.outputs == [str(out)]
    assert out.exists()


def test_agent_records_timings_and_summary(smi_file: Path):
    agent = VSAgent(llm=MockLLM(), config=RuntimeConfig(max_compounds=1000))
    result = agent.run(f"load {smi_file} and count the molecules")
    assert result.tool_sequence == ["load_smiles"]
    assert result.steps[0].seconds >= 0.0
    assert "status=completed" in result.summary()


def test_events_are_emitted(smi_file: Path):
    events: list[str] = []
    agent = VSAgent(llm=MockLLM(), config=RuntimeConfig(max_compounds=1000), on_event=events.append)
    agent.run(f"load {smi_file} and count the molecules", input_path=str(smi_file))
    assert any("guardrail" in event for event in events)
    assert any("load_smiles" in event for event in events)


def test_build_client_rejects_unknown_provider():
    with pytest.raises(ValueError, match="unknown LLM provider"):
        build_client("telepathy")


def test_build_client_returns_mock_without_a_key():
    assert build_client("mock").name == "mock"


def test_graph_version_matches_the_loop(smi_file: Path):
    graph = pytest.importorskip("vs_agent.graph")
    request = f"screen {smi_file} for drug-like compounds, rank them, pick 5 diverse hits"
    loop_result = VSAgent(llm=MockLLM(), config=RuntimeConfig(max_compounds=1000)).run(request)
    graph_result = graph.run_graph(request, llm=MockLLM(), config=RuntimeConfig(max_compounds=1000))
    assert graph_result.status == "completed"
    assert graph_result.tool_sequence == loop_result.tool_sequence


def test_graph_refusal_path():
    graph = pytest.importorskip("vs_agent.graph")
    result = graph.run_graph("what is the melting point of aspirin?", llm=MockLLM())
    assert result.status == "refused"
    assert result.tool_sequence == []


def test_graph_retry_edge_then_abort():
    graph = pytest.importorskip("vs_agent.graph")
    from vs_agent.llm import LLMResponse, ToolCall

    attempts = {"n": 0}

    def flaky_tool(handle: str) -> dict:
        """Fails the first time, then works.

        Args:
            handle: ignored.
        """
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient failure")
        return {"handle": "ok_handle"}

    class Flaky:
        name = "flaky"

        def complete(self, messages, tool_schemas):
            done = [m for m in messages if m["role"] == "tool" and m.get("ok")]
            if done:
                return LLMResponse(text="Finished after a retry.")
            return LLMResponse(tool_calls=[ToolCall(name="flaky_tool", arguments={"handle": "x"})])

    app = graph.build_graph(
        llm=Flaky(), config=RuntimeConfig(max_tool_errors=3), tools=[flaky_tool]
    )
    app.get_graph()  # the graph must be inspectable
    state = app.invoke(
        {
            "request": "retry please",
            "messages": [{"role": "user", "content": "retry please"}],
            "pending_calls": [],
            "steps": [],
            "errors": 0,
            "status": "running",
            "final_text": "",
            "outputs": [],
        },
        {"recursion_limit": 25},
    )
    assert attempts["n"] == 2  # failed once, retried, succeeded
    assert state["errors"] == 1
    assert state["status"] == "completed"


def test_workspace_tables_survive_the_run(smi_file: Path):
    agent = VSAgent(llm=MockLLM(), config=RuntimeConfig(max_compounds=1000))
    result = agent.run(f"load {smi_file} and count the molecules")
    handle = result.steps[0].result["handle"]
    assert get_workspace().path_for(handle).exists()
