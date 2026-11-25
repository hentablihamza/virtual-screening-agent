"""Both execution backends, with Slurm faked through an injected runner."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from vs_agent.backends import LocalBackend, SlurmBackend, get_backend
from vs_agent.backends.base import iter_batches, merge_batch_results
from vs_agent.backends.slurm import TEMPLATE_PATH, render_array_script
from vs_agent.batch_worker import main as worker_main
from vs_agent.batch_worker import score_batch_file
from vs_agent.tools import load_smiles
from vs_agent.workspace import get_workspace

REPO_ROOT = Path(__file__).resolve().parents[1]


def _completed(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=["fake"], returncode=returncode, stdout=stdout, stderr=""
    )


def test_iter_batches_splits_evenly():
    rows = [{"i": i} for i in range(10)]
    assert [len(b) for b in iter_batches(rows, 4)] == [4, 4, 2]
    with pytest.raises(ValueError):
        list(iter_batches(rows, 0))


def test_get_backend_rejects_unknown_name():
    with pytest.raises(KeyError, match="unknown backend"):
        get_backend("kubernetes")


def test_local_backend_batches_and_merges(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    backend = LocalBackend(n_workers=2)
    job = backend.submit_screening_job(loaded["handle"], batch_size=3)
    assert job["n_batches"] == 4
    status = backend.check_job_status(job["job_id"])
    assert status["state"] == "COMPLETED"
    assert status["batches_done"] == 4
    result = backend.collect_results(job["job_id"])
    assert result["n_compounds"] == 10
    rows = get_workspace().load_table(result["handle"])
    assert [r["demo_score"] for r in rows] == sorted((r["demo_score"] for r in rows), reverse=True)


def test_local_backend_single_batch(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    job = LocalBackend().submit_screening_job(loaded["handle"], batch_size=1000)
    assert job["n_batches"] == 1
    assert LocalBackend().collect_results(job["job_id"])["n_compounds"] == 10


def test_batch_worker_cli(tmp_path: Path, smi_file: Path):
    loaded = load_smiles(str(smi_file))
    src = get_workspace().path_for(loaded["handle"])
    out = tmp_path / "batch.out.csv"
    assert worker_main(["--input", str(src), "--output", str(out)]) == 0
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "id,smiles,demo_score"


def test_score_batch_file_counts_rows(tmp_path: Path, smi_file: Path):
    loaded = load_smiles(str(smi_file))
    src = get_workspace().path_for(loaded["handle"])
    n = score_batch_file(src, tmp_path / "o.csv", "random_baseline")
    assert n == 10


def test_merge_batch_results_is_sorted_by_file(tmp_path: Path):
    (tmp_path / "a.out.csv").write_text("id,smiles,demo_score\n1,CCO,0.5\n", encoding="utf-8")
    (tmp_path / "b.out.csv").write_text("id,smiles,demo_score\n2,CCC,0.7\n", encoding="utf-8")
    merged = merge_batch_results(tmp_path)
    assert [r["id"] for r in merged] == ["1", "2"]
    assert merged[1]["demo_score"] == 0.7


def test_array_template_is_rendered_completely():
    script = render_array_script(
        n_batches=7, batch_dir="/b", result_dir="/r", log_dir="/l", scorer="demo_descriptor"
    )
    assert "@@" not in script
    assert "--array=1-7%50" in script
    assert "python -m vs_agent.batch_worker" in script
    assert 'BATCH_DIR="/b"' in script


def test_repo_slurm_template_matches_the_packaged_one():
    repo_copy = REPO_ROOT / "slurm" / "array.sbatch"
    assert repo_copy.read_text(encoding="utf-8") == TEMPLATE_PATH.read_text(encoding="utf-8")


def test_slurm_submit_parses_the_job_id(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    seen: list[list[str]] = []

    def runner(cmd):
        seen.append(list(cmd))
        return _completed(stdout="123456\n")

    backend = SlurmBackend(partition="hpc", runner=runner)
    job = backend.submit_screening_job(loaded["handle"], batch_size=4)
    assert job["job_id"] == "123456"
    assert job["n_batches"] == 3
    assert seen[0][0] == "sbatch"
    script = Path(job["script_path"]).read_text(encoding="utf-8")
    assert "--partition=hpc" in script
    assert "--array=1-3" in script


def test_slurm_submit_raises_when_sbatch_fails(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    backend = SlurmBackend(runner=lambda cmd: _completed(stdout="", returncode=1))
    with pytest.raises(RuntimeError, match="sbatch failed"):
        backend.submit_screening_job(loaded["handle"])


def test_slurm_status_running_then_completed(smi_file: Path):
    loaded = load_smiles(str(smi_file))
    state = {"queued": True}

    def runner(cmd):
        if cmd[0] == "sbatch":
            return _completed(stdout="42\n")
        if cmd[0] == "squeue":
            return _completed(stdout="RUNNING\n" if state["queued"] else "")
        return _completed(stdout="COMPLETED\n")

    backend = SlurmBackend(runner=runner)
    job = backend.submit_screening_job(loaded["handle"], batch_size=5)
    assert backend.check_job_status("42")["state"] == "RUNNING"
    state["queued"] = False
    assert backend.check_job_status("42")["state"] == "COMPLETED"

    # Simulate the array having written its per-batch outputs, then merge.
    result_dir = Path(job["result_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)
    for i in (1, 2):
        (result_dir / f"batch_{i:05d}.out.csv").write_text(
            f"id,smiles,demo_score\nc{i},CCO,0.{i}\n", encoding="utf-8"
        )
    merged = backend.collect_results("42")
    assert merged["n_compounds"] == 2
    assert merged["missing_batches"] == 0


def test_slurm_status_reports_failures(smi_file: Path):
    loaded = load_smiles(str(smi_file))

    def runner(cmd):
        if cmd[0] == "sbatch":
            return _completed(stdout="77\n")
        if cmd[0] == "squeue":
            return _completed(stdout="")
        return _completed(stdout="FAILED\n")

    backend = SlurmBackend(runner=runner)
    backend.submit_screening_job(loaded["handle"], batch_size=5)
    assert backend.check_job_status("77")["state"] == "FAILED"
