"""Scoring tool. Runs the batched scoring step through the selected backend."""

from __future__ import annotations

import time
from typing import Any

from vs_agent.backends import get_backend
from vs_agent.config import get_runtime_config
from vs_agent.scorers import available_scorers
from vs_agent.workspace import get_workspace


def score_compounds(
    handle: str, scorer: str = "demo_descriptor", batch_size: int = 0
) -> dict[str, Any]:
    """Score every compound in a table and return them ranked best first.

    Scoring is batched and executed by the active backend: a local process pool
    (``--backend local``) or a Slurm array job (``--backend slurm``). The default
    ``demo_descriptor`` scorer is a transparent descriptor heuristic shipped so
    the pipeline can be run with public data; it is a DEMO, not an affinity
    predictor, and its ``demo_score`` column must not be read as a potency.

    Args:
        handle: Handle of the compound table to score.
        scorer: Registered scorer name (``demo_descriptor`` or ``random_baseline``).
        batch_size: Compounds per batch; ``0`` uses the backend default.

    Returns:
        A dict with the new ``handle`` (ranked descending by ``demo_score``),
        ``n_compounds``, ``n_batches``, ``backend``, ``scorer``, the elapsed
        ``seconds`` and the ``top_preview`` of the best few compounds.
    """
    if scorer not in available_scorers():
        raise ValueError(f"unknown scorer '{scorer}'; available: {available_scorers()}")

    config = get_runtime_config()
    backend = get_backend(config.backend, **config.backend_kwargs)
    kwargs: dict[str, Any] = {"scorer": scorer}
    if batch_size:
        kwargs["batch_size"] = batch_size
    elif config.batch_size:
        kwargs["batch_size"] = config.batch_size

    started = time.time()
    job = backend.submit_screening_job(handle, **kwargs)
    job_id = job["job_id"]

    deadline = started + config.job_poll_timeout
    while True:
        status = backend.check_job_status(job_id)
        if status["state"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            break
        if time.time() > deadline:
            raise TimeoutError(
                f"screening job {job_id} still {status['state']} after "
                f"{config.job_poll_timeout}s ({status['batches_done']}/{status['n_batches']} batches)"
            )
        time.sleep(config.job_poll_interval)
    if status["state"] != "COMPLETED":
        raise RuntimeError(f"screening job {job_id} ended in state {status['state']}")

    result = backend.collect_results(job_id)
    rows = get_workspace().load_table(result["handle"])
    return {
        "handle": result["handle"],
        "n_compounds": result["n_compounds"],
        "n_batches": result["n_batches"],
        "backend": backend.name,
        "scorer": scorer,
        "seconds": round(time.time() - started, 2),
        "top_preview": [
            {"id": r["id"], "smiles": r["smiles"], "demo_score": r["demo_score"]} for r in rows[:3]
        ],
        "note": "demo_score comes from a demo scorer, not an affinity model.",
    }
