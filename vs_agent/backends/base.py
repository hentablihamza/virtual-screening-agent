"""Shared batching logic for the scoring backends.

Both backends do the same thing: split a compound table into batch files, score
each batch independently, then merge the per-batch results. The only difference
is who runs the batches, a local process pool or a Slurm array.
"""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

BATCH_COLUMNS = ["id", "smiles"]


def iter_batches(rows: Sequence[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    """Yield consecutive slices of ``rows`` of at most ``batch_size`` items."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    for start in range(0, len(rows), batch_size):
        yield list(rows[start : start + batch_size])


def write_batches(rows: Sequence[dict[str, Any]], batch_dir: Path, batch_size: int) -> list[Path]:
    """Write ``rows`` out as ``batch_00001.csv`` ... files and return the paths."""
    batch_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, batch in enumerate(iter_batches(rows, batch_size), start=1):
        path = batch_dir / f"batch_{index:05d}.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=BATCH_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(batch)
        paths.append(path)
    return paths


def merge_batch_results(result_dir: Path) -> list[dict[str, Any]]:
    """Merge every ``*.out.csv`` file in ``result_dir`` into one list of rows."""
    merged: list[dict[str, Any]] = []
    for path in sorted(result_dir.glob("*.out.csv")):
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                row["demo_score"] = float(row["demo_score"])
                merged.append(row)
    return merged


class Backend(ABC):
    """A way of running the batched scoring step."""

    name: str = "base"

    @abstractmethod
    def submit_screening_job(
        self, handle: str, scorer: str = "demo_descriptor", batch_size: int = 50_000
    ) -> dict[str, Any]:
        """Split the table behind ``handle`` into batches and start scoring them."""

    @abstractmethod
    def check_job_status(self, job_id: str) -> dict[str, Any]:
        """Report whether the batches of ``job_id`` are still running."""

    @abstractmethod
    def collect_results(self, job_id: str) -> dict[str, Any]:
        """Merge the finished per-batch outputs into a new compound table."""
