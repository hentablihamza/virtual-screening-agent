"""Every tool, exercised offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vs_agent.tools import (
    cluster_diverse,
    compute_descriptors,
    filter_druglike,
    load_smiles,
    score_compounds,
    write_results,
)
from vs_agent.workspace import get_workspace


def test_load_smiles_reads_and_counts(smi_file: Path):
    result = load_smiles(str(smi_file))
    assert result["n_input"] == 10
    assert result["n_valid"] == 10
    assert result["n_invalid"] == 0
    rows = get_workspace().load_table(result["handle"])
    assert {"id", "smiles", "input_smiles"} <= set(rows[0])
    assert rows[0]["id"] == "aspirin"


def test_load_smiles_drops_invalid_and_strips_salts(smi_file_with_junk: Path):
    result = load_smiles(str(smi_file_with_junk))
    assert result["n_invalid"] == 3
    assert result["n_valid"] == 11
    rows = get_workspace().load_table(result["handle"])
    salt = [r for r in rows if r["id"] == "sodium_acetate"][0]
    assert "Na" not in salt["smiles"]


def test_load_smiles_reads_csv(csv_file: Path):
    result = load_smiles(str(csv_file))
    assert result["n_valid"] == 10


def test_load_smiles_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_smiles(str(tmp_path / "nope.smi"))


def test_load_smiles_missing_column_raises(tmp_path: Path):
    path = tmp_path / "bad.csv"
    path.write_text("name,structure\na,CCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not found"):
        load_smiles(str(path))


def test_compute_descriptors_adds_columns(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    result = compute_descriptors(loaded["handle"])
    assert result["n_compounds"] == 10
    rows = get_workspace().load_table(result["handle"])
    assert {"mw", "logp", "tpsa", "hbd", "hba", "rotatable_bonds"} <= set(rows[0])
    aspirin = [r for r in rows if r["id"] == "aspirin"][0]
    assert 179 < float(aspirin["mw"]) < 181  # 180.16 Da
    assert result["summary"]["mw"] > 0


def test_filter_druglike_keeps_everything_by_default(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    result = filter_druglike(loaded["handle"])
    assert result["n_input"] == 10
    assert result["n_passed"] == 10


def test_filter_druglike_thresholds_are_applied(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    strict = filter_druglike(loaded["handle"], max_mw=100.0)
    assert strict["n_passed"] < 10
    assert strict["n_passed"] + strict["n_failed"] == 10
    assert strict["violation_counts"]["mw"] > 0
    assert strict["thresholds"]["max_mw"] == 100.0


def test_filter_druglike_allows_violations(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    strict = filter_druglike(loaded["handle"], max_mw=100.0, max_violations=0)
    lenient = filter_druglike(loaded["handle"], max_mw=100.0, max_violations=1)
    assert lenient["n_passed"] >= strict["n_passed"]


def test_score_compounds_ranks_descending(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    result = score_compounds(loaded["handle"])
    assert result["n_compounds"] == 10
    assert result["backend"] == "local"
    rows = get_workspace().load_table(result["handle"])
    scores = [float(r["demo_score"]) for r in rows]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert "demo scorer" in result["note"]


def test_score_compounds_rejects_unknown_scorer(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    with pytest.raises(ValueError, match="unknown scorer"):
        score_compounds(loaded["handle"], scorer="magic_affinity_model")


def test_score_compounds_random_baseline_is_deterministic(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    first = score_compounds(loaded["handle"], scorer="random_baseline")
    second = score_compounds(loaded["handle"], scorer="random_baseline")
    ws = get_workspace()
    assert [r["demo_score"] for r in ws.load_table(first["handle"])] == [
        r["demo_score"] for r in ws.load_table(second["handle"])
    ]


def test_cluster_diverse_returns_at_most_n(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    result = cluster_diverse(loaded["handle"], n=4)
    assert result["n_selected"] <= 4
    assert result["n_input"] == 10
    rows = get_workspace().load_table(result["handle"])
    assert len(rows) == result["n_selected"]
    assert len({r["id"] for r in rows}) == result["n_selected"]


def test_cluster_diverse_threshold_controls_redundancy(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    loose = cluster_diverse(loaded["handle"], n=10, similarity_threshold=0.9)
    tight = cluster_diverse(loaded["handle"], n=10, similarity_threshold=0.2)
    assert tight["n_selected"] <= loose["n_selected"]


@pytest.mark.parametrize(
    "bad", [{"n": 0}, {"similarity_threshold": 0.0}, {"similarity_threshold": 1.0}]
)
def test_cluster_diverse_validates_arguments(smi_file: Path, bad: dict):
    loaded = load_smiles(str(smi_file))
    with pytest.raises(ValueError):
        cluster_diverse(loaded["handle"], **bad)


def test_write_results_writes_csv_and_provenance(smi_file: Path, tmp_path: Path):
    loaded = load_smiles(str(smi_file))
    out = tmp_path / "out" / "results.csv"
    result = write_results(loaded["handle"], str(out), top_n=3)
    assert result["n_rows"] == 3
    assert out.exists()
    assert len(out.read_text(encoding="utf-8").strip().splitlines()) == 4  # header + 3
    provenance = json.loads(Path(result["provenance_path"]).read_text(encoding="utf-8"))
    assert provenance["source_handle"] == loaded["handle"]
    assert provenance["n_rows"] == 3
    assert "not an affinity prediction" in provenance["note"]


def test_unknown_handle_raises(smi_file: Path):
    with pytest.raises(FileNotFoundError, match="unknown handle"):
        compute_descriptors("ds_9999")
