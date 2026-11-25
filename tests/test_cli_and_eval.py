"""The command line entry points and the offline evaluation harness."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from vs_agent.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = REPO_ROOT / "data" / "example" / "example_compounds.smi"


def test_example_dataset_is_present_and_documented():
    text = EXAMPLE.read_text(encoding="utf-8")
    assert "NCI Open Database" in text  # provenance header
    compounds = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert len(compounds) == 300


def test_cli_tools_listing(capsys):
    assert cli_main(["tools"]) == 0
    out = capsys.readouterr().out
    assert "load_smiles(" in out
    assert "cluster_diverse(" in out


def test_cli_tools_json(capsys):
    assert cli_main(["tools", "--json"]) == 0
    assert '"name": "score_compounds"' in capsys.readouterr().out


def test_cli_slurm_template(tmp_path: Path, capsys):
    out = tmp_path / "array.sbatch"
    assert cli_main(["slurm-template", "--out", str(out)]) == 0
    assert "#SBATCH --array=" in out.read_text(encoding="utf-8")
    capsys.readouterr()


def test_cli_run_quickstart(tmp_path: Path, capsys):
    code = cli_main(
        [
            "run",
            f"screen {EXAMPLE} and give me 20 diverse drug-like compounds",
            "--llm",
            "mock",
            "--backend",
            "local",
            "--workdir",
            str(tmp_path / "ws"),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "status: completed" in out
    assert "load_smiles -> filter_druglike -> score_compounds -> cluster_diverse" in out
    assert "demo_score" in out


def test_cli_run_refusal(tmp_path: Path, capsys):
    code = cli_main(
        ["run", "what is the melting point of aspirin?", "--workdir", str(tmp_path / "ws")]
    )
    assert code == 0
    assert "status: refused" in capsys.readouterr().out


def test_cli_guardrail_exit_code(tmp_path: Path, capsys):
    code = cli_main(
        [
            "run",
            f"screen {EXAMPLE} and rank the compounds",
            "--max-compounds",
            "10",
            "--workdir",
            str(tmp_path / "ws"),
        ]
    )
    assert code == 2
    assert "guardrail stopped the run" in capsys.readouterr().err


def test_eval_prompts_cover_every_tool_and_the_refusal_path():
    cases = yaml.safe_load((REPO_ROOT / "eval" / "prompts.yaml").read_text(encoding="utf-8"))[
        "cases"
    ]
    assert len(cases) == 10
    used = {tool for case in cases for tool in case["expected_tools"]}
    assert used == {
        "load_smiles",
        "compute_descriptors",
        "filter_druglike",
        "score_compounds",
        "cluster_diverse",
        "write_results",
    }
    assert sum(1 for case in cases if case.get("expect_refusal")) == 2


def test_run_eval_scores_full_marks_offline():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "eval" / "run_eval.py"), "--min-accuracy", "1.0"],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "exact tool-sequence accuracy: 100%" in proc.stdout
