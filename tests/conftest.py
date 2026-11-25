"""Shared fixtures. Every test runs offline: no network, no API key."""

from __future__ import annotations

from pathlib import Path

import pytest

from vs_agent.config import RuntimeConfig, set_runtime_config
from vs_agent.workspace import Workspace, set_workspace

EXAMPLE_SMILES = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("paracetamol", "CC(=O)Nc1ccc(O)cc1"),
    ("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
    ("benzene", "c1ccccc1"),
    ("phenol", "Oc1ccccc1"),
    ("toluene", "Cc1ccccc1"),
    ("naphthalene", "c1ccc2ccccc2c1"),
    ("pyridine", "c1ccncc1"),
    ("indole", "c1ccc2[nH]ccc2c1"),
]


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path) -> Workspace:
    """Point every tool at a throwaway workspace and reset the guardrails."""
    ws = set_workspace(Workspace(tmp_path / "ws"))
    set_runtime_config(RuntimeConfig(backend="local", max_compounds=1000, tool_timeout=60.0))
    return ws


@pytest.fixture
def smi_file(tmp_path: Path) -> Path:
    """A small .smi file with ten real, public molecules."""
    path = tmp_path / "compounds.smi"
    path.write_text(
        "\n".join(f"{smiles}\t{name}" for name, smiles in EXAMPLE_SMILES) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def smi_file_with_junk(tmp_path: Path) -> Path:
    """The same molecules plus three unparseable lines and a salt."""
    path = tmp_path / "compounds_dirty.smi"
    rows = [f"{smiles}\t{name}" for name, smiles in EXAMPLE_SMILES]
    rows += [
        "not_a_smiles\tbad_1",
        "C1CC\tbad_2",
        "[Xx]\tbad_3",
        "CC(=O)[O-].[Na+]\tsodium_acetate",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def csv_file(tmp_path: Path) -> Path:
    path = tmp_path / "compounds.csv"
    lines = ["id,smiles"] + [f"{name},{smiles}" for name, smiles in EXAMPLE_SMILES]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
