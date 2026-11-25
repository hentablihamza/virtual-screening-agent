"""The same agent as a LangGraph ``StateGraph``, with an explicit retry edge.

``vs_agent.agent.VSAgent`` is the plain loop: it shows the tool-calling
mechanics with nothing hidden. This module is the same control flow expressed as
a graph, which is what makes the branching explicit and inspectable:

    plan -> act -> plan ...            (happy path)
    plan -> refuse                     (no tool matches the request)
    act  -> retry -> plan              (tool failed, budget left)
    retry -> abort                     (retry budget exhausted)
    plan -> finalize                   (model answered without a tool)

LangGraph is an optional dependency; import this module only when it is
installed (``pip install vs-agent[graph]``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, TypedDict

from vs_agent.agent import AgentResult, StepRecord, VSAgent
from vs_agent.config import RuntimeConfig, get_runtime_config
from vs_agent.llm import SYSTEM_PROMPT, LLMClient, MockLLM


class AgentState(TypedDict, total=False):
    """What flows between the graph nodes."""

    request: str
    messages: list[dict[str, Any]]
    pending_calls: list[Any]
    steps: list[StepRecord]
    errors: int
    status: str
    final_text: str
    outputs: list[str]


def build_graph(
    llm: LLMClient | None = None,
    config: RuntimeConfig | None = None,
    on_event: Callable[[str], None] | None = None,
    tools: list[Callable[..., Any]] | None = None,
):
    """Compile the screening agent as a LangGraph state graph."""
    from langgraph.graph import END, StateGraph

    runner = VSAgent(
        llm=llm or MockLLM(),
        config=config or get_runtime_config(),
        tools=tools,
        on_event=on_event,
    )
    cfg = runner.config
    emit = runner.on_event

    def plan(state: AgentState) -> AgentState:
        response = runner.llm.complete(state["messages"], runner.schemas)
        if response.tool_calls:
            state["messages"] = state["messages"] + [
                {"role": "assistant", "content": response.text, "tool_calls": response.tool_calls}
            ]
            state["pending_calls"] = list(response.tool_calls)
            return state
        state["pending_calls"] = []
        state["final_text"] = response.text
        state["status"] = "refused" if response.is_refusal else "completed"
        return state

    def act(state: AgentState) -> AgentState:
        messages = list(state["messages"])
        steps = list(state.get("steps", []))
        outputs = list(state.get("outputs", []))
        failed = False
        for call in state.get("pending_calls", []):
            emit(f"[graph] {call.name}")
            step = runner._execute(call)
            steps.append(step)
            if step.ok:
                if call.name == "write_results" and isinstance(step.result, dict):
                    outputs.append(str(step.result.get("output_path")))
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
            else:
                failed = True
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
        state["messages"] = messages
        state["steps"] = steps
        state["outputs"] = outputs
        state["pending_calls"] = []
        state["status"] = "tool_error" if failed else "running"
        return state

    def retry(state: AgentState) -> AgentState:
        state["errors"] = state.get("errors", 0) + 1
        emit(f"[graph] retry {state['errors']}/{cfg.max_tool_errors}")
        state["status"] = "running"
        return state

    def abort(state: AgentState) -> AgentState:
        state["status"] = "aborted"
        state["final_text"] = (
            f"Aborted after {state.get('errors', 0)} tool errors (budget {cfg.max_tool_errors})."
        )
        return state

    def refuse(state: AgentState) -> AgentState:
        state["status"] = "refused"
        emit("[graph] refused")
        return state

    def finalize(state: AgentState) -> AgentState:
        state["status"] = "completed"
        return state

    def after_plan(state: AgentState) -> str:
        if state.get("pending_calls"):
            return "act"
        return "refuse" if state.get("status") == "refused" else "finalize"

    def after_act(state: AgentState) -> str:
        if state.get("status") != "tool_error":
            return "plan"
        return "retry" if state.get("errors", 0) + 1 < cfg.max_tool_errors else "abort"

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("act", act)
    graph.add_node("retry", retry)
    graph.add_node("abort", abort)
    graph.add_node("refuse", refuse)
    graph.add_node("finalize", finalize)
    graph.set_entry_point("plan")
    graph.add_conditional_edges(
        "plan", after_plan, {"act": "act", "refuse": "refuse", "finalize": "finalize"}
    )
    graph.add_conditional_edges(
        "act", after_act, {"plan": "plan", "retry": "retry", "abort": "abort"}
    )
    graph.add_edge("retry", "plan")
    graph.add_edge("abort", END)
    graph.add_edge("refuse", END)
    graph.add_edge("finalize", END)
    return graph.compile()


def run_graph(
    request: str,
    llm: LLMClient | None = None,
    config: RuntimeConfig | None = None,
    on_event: Callable[[str], None] | None = None,
    tools: list[Callable[..., Any]] | None = None,
) -> AgentResult:
    """Run the graph version and return the same :class:`AgentResult`."""
    cfg = config or get_runtime_config()
    app = build_graph(llm=llm, config=cfg, on_event=on_event, tools=tools)
    initial: AgentState = {
        "request": request,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": request},
        ],
        "pending_calls": [],
        "steps": [],
        "errors": 0,
        "status": "running",
        "final_text": "",
        "outputs": [],
    }
    final = app.invoke(initial, {"recursion_limit": max(10, cfg.max_steps * 4)})
    return AgentResult(
        request=request,
        status=final.get("status", "completed"),
        steps=list(final.get("steps", [])),
        final_text=final.get("final_text", ""),
        outputs=list(final.get("outputs", [])),
    )
