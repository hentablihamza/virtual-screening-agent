"""Local backend: the same batching as Slurm, run in a process pool."""

from __future__ import annotations

import datetime as _dt
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

from vs_agent.backends.base import Backend, merge_batch_results, write_batches
from vs_agent.batch_worker import _score_batch_star
from vs_agent.workspace import get_workspace


class LocalBackend(Backend):
    """Run the batches with :mod:`multiprocessing` on this machine.

    Batches are written, scored and merged exactly as on the cluster, so the
    project runs end to end with no scheduler. Because the pool is blocking,
    ``submit_screening_job`` returns once every batch is done and
    ``check_job_status`` reports ``COMPLETED`` straight away.
    """

    name = "local"

    def __init__(self, n_workers: int | None = None) -> None:
        self.n_workers = n_workers or max(1, min(4, (os.cpu_count() or 2)))

    def _job_dir(self, job_id: str) -> Path:
        return get_workspace().root / "jobs" / job_id

    def submit_screening_job(
        self, handle: str, scorer: str = "demo_descriptor", batch_size: int = 50_000
    ) -> dict[str, Any]:
        ws = get_workspace()
        rows = ws.load_table(handle)
        job_id = f"local-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{handle}"
        job_dir = self._job_dir(job_id)
        batch_dir, result_dir = job_dir / "batches", job_dir / "results"
        batches = write_batches(rows, batch_dir, batch_size)

        tasks = [(str(p), str(result_dir / f"{p.stem}.out.csv"), scorer) for p in batches]
        if len(tasks) > 1 and self.n_workers > 1:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=min(self.n_workers, len(tasks))) as pool:
                pool.map(_score_batch_star, tasks)
        else:
            for task in tasks:
                _score_batch_star(task)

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
            "submitted_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        (job_dir / "job.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        return state

    def check_job_status(self, job_id: str) -> dict[str, Any]:
        job_dir = self._job_dir(job_id)
        state = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        done = len(list(Path(state["result_dir"]).glob("*.out.csv")))
        return {
            "job_id": job_id,
            "state": "COMPLETED" if done == state["n_batches"] else "RUNNING",
            "batches_done": done,
            "n_batches": state["n_batches"],
        }

    def collect_results(self, job_id: str) -> dict[str, Any]:
        job_dir = self._job_dir(job_id)
        state = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        rows = merge_batch_results(Path(state["result_dir"]))
        rows.sort(key=lambda r: r["demo_score"], reverse=True)
        ws = get_workspace()
        handle = ws.save_table(rows, ["id", "smiles", "demo_score"], prefix="scored")
        return {
            "job_id": job_id,
            "handle": handle,
            "n_compounds": len(rows),
            "n_batches": state["n_batches"],
            "scorer": state["scorer"],
        }
