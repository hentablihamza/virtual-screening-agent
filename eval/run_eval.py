#!/usr/bin/env python3
"""Score the agent's tool selection against ``eval/prompts.yaml``.

Runs entirely offline with the deterministic mock planner, so CI can execute it
with no API key and no network:

    python eval/run_eval.py                     # mock LLM, plain loop
    python eval/run_eval.py --engine graph      # LangGraph version
    python eval/run_eval.py --llm openai        # score a real model, needs a key

Two numbers are reported: exact-sequence accuracy (the whole plan matched) and
step accuracy (position-by-position agreement), plus whether every refusal case
was refused.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from vs_agent.agent import VSAgent  # noqa: E402
from vs_agent.config import RuntimeConfig, set_runtime_config  # noqa: E402
from vs_agent.guardrails import GuardrailError  # noqa: E402
from vs_agent.llm import build_client  # noqa: E402
from vs_agent.workspace import Workspace, set_workspace  # noqa: E402


def step_accuracy(expected: list[str], actual: list[str]) -> float:
    if not expected and not actual:
        return 1.0
    length = max(len(expected), len(actual))
    matches = sum(1 for i in range(length) if _at(expected, i) == _at(actual, i))
    return matches / length


def _at(sequence: list[str], index: int) -> str | None:
    return sequence[index] if index < len(sequence) else None


def run_case(case: dict, llm_name: str, model: str | None, engine: str, workdir: Path) -> dict:
    set_workspace(Workspace(workdir))
    config = set_runtime_config(RuntimeConfig(backend="local", max_compounds=250_000))
    llm = build_client(llm_name, model)
    expected = list(case.get("expected_tools", []))
    try:
        if engine == "graph":
            from vs_agent.graph import run_graph

            result = run_graph(case["prompt"], llm=llm, config=config)
        else:
            result = VSAgent(llm=llm, config=config).run(case["prompt"])
        actual = result.tool_sequence
        refused = result.refused
        error = ""
    except (GuardrailError, Exception) as exc:  # noqa: BLE001 - a crash is a failed case
        actual, refused, error = [], False, f"{type(exc).__name__}: {exc}"

    refusal_ok = bool(case.get("expect_refusal")) == refused
    exact = actual == expected and refusal_ok and not error
    return {
        "id": case["id"],
        "expected": expected,
        "actual": actual,
        "expect_refusal": bool(case.get("expect_refusal")),
        "refused": refused,
        "exact": exact,
        "step_accuracy": round(step_accuracy(expected, actual), 3),
        "error": error,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", default=str(Path(__file__).with_name("prompts.yaml")))
    parser.add_argument("--llm", default="mock", choices=["mock", "openai", "anthropic"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--engine", default="loop", choices=["loop", "graph"])
    parser.add_argument("--min-accuracy", type=float, default=0.0, help="exit 1 below this")
    parser.add_argument("--json", default=None, help="also write the per-case results here")
    args = parser.parse_args(argv)

    cases = yaml.safe_load(Path(args.prompts).read_text(encoding="utf-8"))["cases"]
    previous_cwd = Path.cwd()
    results = []
    with tempfile.TemporaryDirectory(prefix="vs-agent-eval-") as tmp:
        import os
        import shutil

        # The prompts use repo-relative data paths, so give the run a sandbox
        # with its own copy of data/ and let any written results land there.
        shutil.copytree(REPO_ROOT / "data", Path(tmp) / "data")
        os.chdir(tmp)
        try:
            for index, case in enumerate(cases, start=1):
                results.append(
                    run_case(case, args.llm, args.model, args.engine, Path(tmp) / f"case{index}")
                )
        finally:
            os.chdir(previous_cwd)

    width = max(len(r["id"]) for r in results)
    print(f"vs-agent evaluation | llm={args.llm} engine={args.engine} cases={len(results)}")
    print()
    for r in results:
        mark = "PASS" if r["exact"] else "FAIL"
        print(f"{mark}  {r['id'].ljust(width)}  {' -> '.join(r['actual']) or '(refused)'}")
        if not r["exact"]:
            print(f"      expected: {' -> '.join(r['expected']) or '(refusal)'}")
            if r["error"]:
                print(f"      error: {r['error']}")

    exact = sum(1 for r in results if r["exact"]) / len(results)
    steps = sum(r["step_accuracy"] for r in results) / len(results)
    refusals = [r for r in results if r["expect_refusal"]]
    refusal_rate = sum(1 for r in refusals if r["refused"]) / len(refusals) if refusals else 1.0
    print()
    print(
        f"exact tool-sequence accuracy: {exact:.0%} ({sum(r['exact'] for r in results)}/{len(results)})"
    )
    print(f"step accuracy:                {steps:.0%}")
    print(f"refusals handled correctly:   {refusal_rate:.0%} ({len(refusals)} cases)")

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")

    if exact < args.min_accuracy:
        print(f"\nFAILED: exact accuracy {exact:.0%} below the {args.min_accuracy:.0%} threshold")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
