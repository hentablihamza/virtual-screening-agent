"""Command line interface: ``vs-agent run "screen this file ..."``."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from vs_agent import __version__
from vs_agent.agent import AgentResult, VSAgent
from vs_agent.config import RuntimeConfig, set_runtime_config
from vs_agent.guardrails import GuardrailError
from vs_agent.llm import build_client
from vs_agent.registry import build_schemas
from vs_agent.tools import ALL_TOOLS
from vs_agent.workspace import Workspace, get_workspace, set_workspace

_FILE_RE = re.compile(r"[\w./\\-]+\.(?:smi|csv|txt)")


def _find_input_path(request: str, explicit: str | None) -> str | None:
    """The compound file for this run: the flag if given, else the first
    existing path mentioned in the request."""
    if explicit:
        return explicit
    for candidate in _FILE_RE.findall(request):
        if Path(candidate).exists():
            return candidate
    return None


def _print_table(rows: list[dict[str, Any]], limit: int = 10) -> None:
    if not rows:
        print("(no rows)")
        return
    columns = [c for c in rows[0] if c != "input_smiles"][:6]
    widths = {c: max(len(c), *(len(str(r.get(c, ""))[:34]) for r in rows[:limit])) for c in columns}
    header = "  ".join(c.ljust(widths[c]) for c in columns)
    print(header)
    print("  ".join("-" * widths[c] for c in columns))
    for row in rows[:limit]:
        print("  ".join(str(row.get(c, ""))[:34].ljust(widths[c]) for c in columns))
    if len(rows) > limit:
        print(f"... {len(rows) - limit} more rows")


def _report(result: AgentResult) -> None:
    print()
    print(f"status: {result.status}")
    print(f"tools:  {' -> '.join(result.tool_sequence) or 'none'}")
    if result.final_text:
        print(f"agent:  {result.final_text.strip()}")
    successful = [s for s in result.steps if s.ok and isinstance(s.result, dict)]
    final_handle = next(
        (s.result["handle"] for s in reversed(successful) if "handle" in s.result), None
    )
    if final_handle:
        print()
        print(f"final table ({final_handle}):")
        _print_table(get_workspace().load_table(final_handle))
    for path in result.outputs:
        print(f"\nwrote: {path}")


def cmd_run(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir)
    set_workspace(Workspace(workdir))
    config = set_runtime_config(
        RuntimeConfig(
            backend=args.backend,
            batch_size=args.batch_size,
            max_compounds=args.max_compounds,
            tool_timeout=args.tool_timeout,
            max_tool_errors=args.max_tool_errors,
            max_steps=args.max_steps,
        )
    )
    llm = build_client(args.llm, args.model)
    on_event = (lambda msg: print(msg, flush=True)) if not args.quiet else None
    input_path = _find_input_path(args.request, args.input)

    print(
        f"vs-agent {__version__} | llm={llm.name} | backend={config.backend} | engine={args.engine}"
    )
    print(f"request: {args.request}")
    print()

    try:
        if args.engine == "graph":
            from vs_agent.graph import run_graph

            if input_path:
                from vs_agent.guardrails import enforce_compound_limit

                n = enforce_compound_limit(input_path, config.max_compounds)
                if on_event:
                    on_event(
                        f"guardrail: {n} compounds in {input_path}, cap {config.max_compounds}"
                    )
            result = run_graph(args.request, llm=llm, config=config, on_event=on_event)
        else:
            agent = VSAgent(llm=llm, config=config, on_event=on_event)
            result = agent.run(args.request, input_path=input_path)
    except GuardrailError as exc:
        print(f"\nguardrail stopped the run: {exc}", file=sys.stderr)
        return 2

    _report(result)
    return 0 if result.status in {"completed", "refused"} else 1


def cmd_tools(args: argparse.Namespace) -> int:
    schemas = build_schemas(ALL_TOOLS)
    if args.json:
        print(json.dumps(schemas, indent=2, default=str))
        return 0
    for schema in schemas:
        params = ", ".join(schema["parameters"]["properties"])
        print(f"{schema['name']}({params})")
        print(f"    {schema['description']}")
    return 0


def cmd_slurm_template(args: argparse.Namespace) -> int:
    from vs_agent.backends.slurm import TEMPLATE_PATH

    text = TEMPLATE_PATH.read_text(encoding="utf-8")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vs-agent", description="An LLM tool-calling agent for virtual screening."
    )
    parser.add_argument("--version", action="version", version=f"vs-agent {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a plain-English screening request")
    run.add_argument("request", help="e.g. 'screen data/example/example_compounds.smi ...'")
    run.add_argument("--input", help="compound file (otherwise taken from the request)")
    run.add_argument("--backend", choices=["local", "slurm"], default="local")
    run.add_argument("--llm", choices=["mock", "openai", "anthropic"], default="mock")
    run.add_argument("--model", default=None, help="model name for the chosen provider")
    run.add_argument("--engine", choices=["loop", "graph"], default="loop")
    run.add_argument("--workdir", default=".vs_agent_runs/latest", help="where intermediates go")
    run.add_argument("--batch-size", type=int, default=0, help="compounds per batch (0 = default)")
    run.add_argument("--max-compounds", type=int, default=250_000, help="guardrail: input size cap")
    run.add_argument(
        "--tool-timeout", type=float, default=600.0, help="guardrail: seconds per tool"
    )
    run.add_argument("--max-tool-errors", type=int, default=3, help="guardrail: retry budget")
    run.add_argument("--max-steps", type=int, default=12, help="guardrail: loop ceiling")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_run)

    tools = sub.add_parser("tools", help="list the tools exposed to the model")
    tools.add_argument("--json", action="store_true", help="print the raw JSON schemas")
    tools.set_defaults(func=cmd_tools)

    tmpl = sub.add_parser("slurm-template", help="print or write the Slurm array template")
    tmpl.add_argument("--out", default=None, help="write the template here instead of stdout")
    tmpl.set_defaults(func=cmd_slurm_template)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
