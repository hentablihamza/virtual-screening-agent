"""Turn the plain Python tool functions into provider-agnostic tool schemas.

The schema is generated from the signature and the Google-style docstring, so
the docstring the next developer reads is literally the description the model
reads. Nothing is duplicated by hand.
"""

from __future__ import annotations

import inspect
import re
import types
import typing
from collections.abc import Callable, Iterable
from typing import Any, get_args, get_origin

_JSON_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _json_type(annotation: Any) -> str:
    """Map a Python annotation to a JSON Schema type name.

    Handles ``from __future__ import annotations`` (string annotations are
    resolved by the caller) and optional unions such as ``int | None``.
    """
    if get_origin(annotation) in (types.UnionType, typing.Union):
        for arg in get_args(annotation):
            if arg is not type(None):
                return _json_type(arg)
    origin = get_origin(annotation)
    if origin is not None:
        return _JSON_TYPES.get(origin, "string")
    return _JSON_TYPES.get(annotation, "string")


def _resolve_hints(fn: Callable[..., Any]) -> dict[str, Any]:
    """Type hints with string annotations resolved, falling back to raw values."""
    try:
        return typing.get_type_hints(fn)
    except Exception:  # pragma: no cover - exotic annotations
        return dict(getattr(fn, "__annotations__", {}))


def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into a summary and per-argument help."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary: list[str] = []
    args: dict[str, str] = {}
    section = "summary"
    current: str | None = None
    for line in lines:
        stripped = line.strip()
        header = stripped.rstrip(":").lower()
        if header in {"args", "arguments", "parameters"} and stripped.endswith(":"):
            section = "args"
            current = None
            continue
        if header in {"returns", "raises", "example", "examples", "notes"} and stripped.endswith(
            ":"
        ):
            section = "other"
            current = None
            continue
        if section == "summary":
            summary.append(stripped)
        elif section == "args":
            match = re.match(r"^(\*{0,2}\w+)\s*(\([^)]*\))?:\s*(.*)$", stripped)
            if match:
                current = match.group(1)
                args[current] = match.group(3).strip()
            elif current and stripped:
                args[current] = f"{args[current]} {stripped}".strip()
    description = " ".join(part for part in " ".join(summary).split())
    return description, args


def tool_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Build one OpenAI/Anthropic-compatible JSON schema for ``fn``."""
    description, arg_docs = parse_docstring(fn.__doc__)
    signature = inspect.signature(fn)
    hints = _resolve_hints(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in signature.parameters.items():
        if name == "self":
            continue
        prop: dict[str, Any] = {"type": _json_type(hints.get(name, str))}
        if name in arg_docs:
            prop["description"] = arg_docs[name]
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            prop["default"] = param.default
        properties[name] = prop
    return {
        "name": fn.__name__,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def build_schemas(tools: Iterable[Callable[..., Any]]) -> list[dict[str, Any]]:
    """Schemas for every tool, in the order given."""
    return [tool_schema(fn) for fn in tools]


def to_openai_format(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wrap schemas in the OpenAI ``{"type": "function", ...}`` envelope."""
    return [{"type": "function", "function": schema} for schema in schemas]


def to_anthropic_format(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rename ``parameters`` to ``input_schema`` for the Anthropic messages API."""
    return [
        {
            "name": schema["name"],
            "description": schema["description"],
            "input_schema": schema["parameters"],
        }
        for schema in schemas
    ]
