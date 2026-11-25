"""Slurm backend: submit the batches as an array job, poll it, merge the output.

The agent treats this as a long-running, asynchronous tool: it submits, polls
``check_job_status`` until the array leaves the queue, then merges with
``collect_results``. Checkpointing is handled in the array script, which skips
any batch whose output already exists, so a resubmission only redoes what failed.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from vs_agent.backends.base import Backend, merge_batch_results, write_batches
from vs_agent.workspace import get_workspace

TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "templates" / "array.sbatch"

CommandRunner = Callable[[Sequence[str]], subprocess.CompletedProcess]


def _default_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), capture_output=True, text=True, check=False, timeout=120)


def render_array_script(
    n_batches: int,
    batch_dir: str,
    result_dir: str,
    log_dir: str,
    scorer: str = "demo_descriptor",
    partition: str = "general",
    cpus: int = 2,
    mem: str = "8G",
    time_limit: str = "02:00:00",
    max_concurrent: int = 50,
) -> str:
    """Fill the bundled ``array.sbatch`` template and return the script text."""
    text = TEMPLATE_PATH.read_text(encoding="utf-8")
    replacements = {
        "@@N_BATCHES@@": str(n_batches),
        "@@MAX_CONCURRENT@@": str(max_concurrent),
        "@@CPUS@@": str(cpus),
        "@@MEM@@": mem,
        "@@TIME@@": time_limit,
        "@@PARTITION@@": partition,
        "@@LOG_DIR@@": log_dir,
        "@@BATCH_DIR@@": batch_dir,
        "@@RESULT_DIR@@": result_dir,
        "@@SCORER@@": scorer,
    }
    for token, value in replacements.items():
        text = text.replace(token, value)
    return text


class SlurmBackend(Backend):
    """Run the batches as a Slurm array job via ``sbatch``/``squeue``/``sacct``."""

    name = "slurm"

    def __init__(
        self,
        partition: str = "general",
        cpus: int = 2,
        mem: str = "8G",
        time_limit: str = "02:00:00",
        max_concurrent: int = 50,
        runner: CommandRunner | None = None,
    ) -> None:
        self.partition = partition
        self.cpus = cpus
        self.mem = mem
        self.time_limit = time_limit
        self.max_concurrent = max_concurrent
        self._run = runner or _default_runner

    def _job_dir(self, job_id: str) -> Path:
        return get_workspace().root / "jobs" / job_id

    def submit_screening_job(
        self, handle: str, scorer: str = "demo_descriptor", batch_size: int = 1_000_000
    ) -> dict[str, Any]:
        ws = get_workspace()
        rows = ws.load_table(handle)
        staging = ws.root / "jobs" / f"staging-{handle}"
        batch_dir, result_dir, log_dir = staging / "batches", staging / "results", staging / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        batches = write_batches(rows, batch_dir, batch_size)

        script = render_array_script(
            n_batches=len(batches),
            batch_dir=str(batch_dir),
            result_dir=str(result_dir),
            log_dir=str(log_dir),
            scorer=scorer,
            partition=self.partition,
            cpus=self.cpus,
            mem=self.mem,
            time_limit=self.time_limit,
            max_concurrent=self.max_concurrent,
        )
        script_path = staging / "array.sbatch"
        script_path.write_text(script, encoding="utf-8")

        proc = self._run(["sbatch", "--parsable", str(script_path)])
        if proc.returncode != 0:
            raise RuntimeError(
                f"sbatch failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        match = re.search(r"\d+", proc.stdout)
        if not match:
            raise RuntimeError(f"could not parse a job id from sbatch output: {proc.stdout!r}")
        job_id = match.group(0)

        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "job_id": job_id,
            "backend": self.name,
            "scorer": scorer,
            "source_handle": handle,
            "n_compounds": len(rows),
            "n_batches": len(batches),
            "batch_size": batch_size,
            "batch_dir": str(batch_dir),
            "result_dir": str(result_dir),
            "log_dir": str(log_dir),
            "script_path": str(script_path),
            "submitted_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        (job_dir / "job.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        return state

    def check_job_status(self, job_id: str) -> dict[str, Any]:
        state = json.loads((self._job_dir(job_id) / "job.json").read_text(encoding="utf-8"))
        done = len(list(Path(state["result_dir"]).glob("*.out.csv")))

        squeue = self._run(["squeue", "--job", job_id, "--noheader", "--format=%T"])
        queued_states = {line.strip() for line in squeue.stdout.splitlines() if line.strip()}
        if queued_states:
            status = "RUNNING" if "RUNNING" in queued_states else sorted(queued_states)[0]
        else:
            sacct = self._run(
                ["sacct", "--jobs", job_id, "--noheader", "--parsable2", "--format=State"]
            )
            acct_states = {
                line.split("|")[0].strip() for line in sacct.stdout.splitlines() if line.strip()
            }
            if any(s.startswith("FAILED") or s.startswith("CANCELLED") for s in acct_states):
                status = "FAILED"
            elif acct_states:
                status = "COMPLETED"
            else:
                status = "COMPLETED" if done == state["n_batches"] else "UNKNOWN"
        return {
            "job_id": job_id,
            "state": status,
            "batches_done": done,
            "n_batches": state["n_batches"],
            "slurm_states": sorted(queued_states),
        }

    def collect_results(self, job_id: str) -> dict[str, Any]:
        state = json.loads((self._job_dir(job_id) / "job.json").read_text(encoding="utf-8"))
        rows = merge_batch_results(Path(state["result_dir"]))
        rows.sort(key=lambda r: r["demo_score"], reverse=True)
        handle = get_workspace().save_table(rows, ["id", "smiles", "demo_score"], prefix="scored")
        missing = state["n_batches"] - len(list(Path(state["result_dir"]).glob("*.out.csv")))
        return {
            "job_id": job_id,
            "handle": handle,
            "n_compounds": len(rows),
            "n_batches": state["n_batches"],
            "missing_batches": max(0, missing),
            "scorer": state["scorer"],
        }
