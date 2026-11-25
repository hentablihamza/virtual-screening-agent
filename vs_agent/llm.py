"""Provider-agnostic LLM clients plus the offline mock planner.

Three implementations share one tiny interface:

* :class:`OpenAIClient` - any OpenAI-compatible ``/chat/completions`` endpoint.
* :class:`AnthropicClient` - the Anthropic ``/v1/messages`` API.
* :class:`MockLLM` - a deterministic rule-based planner that needs no network
  and no API key, so the tests, CI and ``eval/run_eval.py`` can run offline.

API keys are read from the environment (``OPENAI_API_KEY``,
``ANTHROPIC_API_KEY``). Nothing is ever hardcoded and nothing is written to the
workspace.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from vs_agent.registry import to_anthropic_format, to_openai_format

SYSTEM_PROMPT = """You are vs-agent, a virtual screening assistant.

You plan and run cheminformatics screening workflows by calling the tools you
are given, one at a time, passing the `handle` returned by one tool as the input
of the next. Load compounds before anything else. Rank with score_compounds
before any diversity selection. Only write a results file when the user asks for
one. When the request cannot be served by the available tools, do not improvise:
reply with a short refusal starting with the word REFUSE and explain what the
tools can do instead.

The bundled scorer is a demo descriptor heuristic, not an affinity predictor.
Never describe its output as a predicted potency or activity.
"""


@dataclass
class ToolCall:
    """One tool invocation requested by the model."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = "call_1"


@dataclass
class LLMResponse:
    """What a model returned: either tool calls, or final text, or both."""

    tool_calls: list[ToolCall] = field(default_factory=list)
    text: str = ""

    @property
    def is_refusal(self) -> bool:
        return not self.tool_calls and self.text.strip().upper().startswith("REFUSE")


@runtime_checkable
class LLMClient(Protocol):
    """The whole provider interface: one method."""

    name: str

    def complete(
        self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]
    ) -> LLMResponse:
        """Return the model's next move given the conversation so far."""
        ...


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # pragma: no cover - network path
        raise RuntimeError(f"LLM API error {exc.code}: {exc.read().decode('utf-8')[:500]}") from exc


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the agent's internal transcript to OpenAI chat messages."""
    out: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role in {"system", "user"}:
            out.append({"role": role, "content": message["content"]})
        elif role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": message.get("content") or None}
            if message.get("tool_calls"):
                entry["tool_calls"] = [
                    {
                        "id": call.call_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        },
                    }
                    for call in message["tool_calls"]
                ]
            out.append(entry)
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": message.get("call_id", "call_1"),
                    "content": message.get("content")
                    or json.dumps(message.get("result", {}), default=str),
                }
            )
    return out


def to_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the agent's internal transcript to Anthropic messages."""
    out: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            continue
        if role == "user":
            out.append({"role": "user", "content": message["content"]})
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            if message.get("content"):
                blocks.append({"type": "text", "text": message["content"]})
            for call in message.get("tool_calls") or []:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.call_id,
                        "name": call.name,
                        "input": call.arguments,
                    }
                )
            out.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": message.get("call_id", "call_1"),
                            "content": message.get("content")
                            or json.dumps(message.get("result", {}), default=str),
                            "is_error": not message.get("ok", True),
                        }
                    ],
                }
            )
    return out


class OpenAIClient:
    """Any OpenAI-compatible chat-completions endpoint (OpenAI, vLLM, Ollama...)."""

    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"{self.api_key_env} is not set; export it or run with --llm mock")
        return key

    def complete(self, messages, tool_schemas):  # pragma: no cover - network path
        payload = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "tools": to_openai_format(tool_schemas),
            "tool_choice": "auto",
        }
        data = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            {"Authorization": f"Bearer {self._api_key()}"},
            self.timeout,
        )
        message = data["choices"][0]["message"]
        calls = [
            ToolCall(
                name=call["function"]["name"],
                arguments=json.loads(call["function"].get("arguments") or "{}"),
                call_id=call.get("id", "call_1"),
            )
            for call in message.get("tool_calls") or []
        ]
        return LLMResponse(tool_calls=calls, text=message.get("content") or "")


class AnthropicClient:
    """The Anthropic messages API with tool use."""

    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        base_url: str = "https://api.anthropic.com/v1",
        api_key_env: str = "ANTHROPIC_API_KEY",
        timeout: float = 120.0,
        max_tokens: int = 2048,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_tokens = max_tokens

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"{self.api_key_env} is not set; export it or run with --llm mock")
        return key

    def complete(self, messages, tool_schemas):  # pragma: no cover - network path
        system = "".join(m["content"] for m in messages if m["role"] == "system")
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system or SYSTEM_PROMPT,
            "messages": to_anthropic_messages(messages),
            "tools": to_anthropic_format(tool_schemas),
        }
        data = _post_json(
            f"{self.base_url}/messages",
            payload,
            {"x-api-key": self._api_key(), "anthropic-version": "2023-06-01"},
            self.timeout,
        )
        calls, text = [], []
        for block in data.get("content", []):
            if block.get("type") == "tool_use":
                calls.append(
                    ToolCall(
                        name=block["name"],
                        arguments=block.get("input") or {},
                        call_id=block.get("id", "call_1"),
                    )
                )
            elif block.get("type") == "text":
                text.append(block.get("text", ""))
        return LLMResponse(tool_calls=calls, text="".join(text))


# --------------------------------------------------------------------------- #
# Offline mock
# --------------------------------------------------------------------------- #

_FILE_RE = re.compile(r"[\w./\\-]+\.(?:smi|csv|txt)")
_COUNT_RE = re.compile(r"\b(\d{1,6})\b")

_INTENT_KEYWORDS = {
    "load_smiles": ("smiles", "compound", "library", "molecule", "ligand", ".smi", ".csv"),
    "compute_descriptors": ("descriptor", "propert", "mw", "molecular weight", "logp", "tpsa"),
    "filter_druglike": ("drug-like", "druglike", "drug like", "lipinski", "veber", "filter"),
    "score_compounds": ("score", "scoring", "rank", "best", "top", "screen", "screening"),
    "cluster_diverse": ("diverse", "diversity", "cluster", "representative", "scaffold spread"),
    "write_results": ("csv", "write", "save", "export", "file", "report", "table"),
}


class MockLLM:
    """A deterministic planner used for tests, CI and evaluation.

    It reads the user request, picks the tools whose keywords it matches, and
    walks that plan one call at a time, threading the ``handle`` from the last
    tool result into the next call. It never reaches the network. It is a test
    double, not a model, and deliberately knows nothing about chemistry beyond
    the keyword table above.
    """

    name = "mock"

    def __init__(self, default_output: str = "results.csv") -> None:
        self.default_output = default_output

    @staticmethod
    def _matches(request: str, tool: str) -> bool:
        return any(word in request for word in _INTENT_KEYWORDS[tool])

    def plan(self, request: str) -> list[str]:
        """The tool sequence this request should produce (empty means refuse)."""
        text = request.lower()
        has_file = bool(_FILE_RE.search(request))
        screening_intent = any(self._matches(text, tool) for tool in _INTENT_KEYWORDS)
        if not (has_file and screening_intent):
            return []

        steps = ["load_smiles"]
        if self._matches(text, "compute_descriptors"):
            steps.append("compute_descriptors")
        if self._matches(text, "filter_druglike"):
            steps.append("filter_druglike")
        if self._matches(text, "score_compounds"):
            steps.append("score_compounds")
        if self._matches(text, "cluster_diverse"):
            steps.append("cluster_diverse")
        if self._matches(text, "write_results"):
            steps.append("write_results")
        return steps

    def complete(self, messages, tool_schemas):
        request = next((m["content"] for m in messages if m["role"] == "user"), "")
        plan = self.plan(request)
        if not plan:
            return LLMResponse(
                text=(
                    "REFUSE: none of my tools cover this request. I can load and "
                    "standardize a compound file, compute descriptors, apply "
                    "drug-likeness filters, score and rank with the demo scorer, "
                    "pick a diverse subset and write a results CSV."
                )
            )

        done = [m["name"] for m in messages if m["role"] == "tool" and m.get("ok", True)]
        step_index = len(done)
        if step_index >= len(plan):
            return LLMResponse(
                text=(
                    f"Finished: ran {' -> '.join(plan)}. Scores come from the demo "
                    "scorer and are not affinity predictions."
                )
            )

        tool = plan[step_index]
        last_handle = next(
            (
                m["result"].get("handle")
                for m in reversed(messages)
                if m["role"] == "tool" and isinstance(m.get("result"), dict)
            ),
            None,
        )
        args: dict[str, Any] = {}
        if tool == "load_smiles":
            match = _FILE_RE.search(request)
            args["path"] = match.group(0) if match else ""
        else:
            args["handle"] = last_handle or ""
        if tool == "cluster_diverse":
            numbers = [int(n) for n in _COUNT_RE.findall(request) if 1 <= int(n) <= 100_000]
            if numbers:
                args["n"] = numbers[0]
        if tool == "write_results":
            match = re.search(r"[\w./\\-]+\.csv", request)
            args["output_path"] = match.group(0) if match else self.default_output
        return LLMResponse(tool_calls=[ToolCall(name=tool, arguments=args)])


def build_client(provider: str, model: str | None = None) -> LLMClient:
    """Build a client from a provider name: ``mock``, ``openai`` or ``anthropic``."""
    provider = provider.lower()
    if provider == "mock":
        return MockLLM()
    if provider == "openai":
        return OpenAIClient(model=model or "gpt-4o-mini")
    if provider == "anthropic":
        return AnthropicClient(model=model or "claude-sonnet-4-5")
    raise ValueError(f"unknown LLM provider '{provider}' (mock, openai, anthropic)")
