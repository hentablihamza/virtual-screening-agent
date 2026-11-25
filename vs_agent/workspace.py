"""Run workspace: where intermediate compound tables live.

Every tool reads and writes *handles*. A handle is an opaque string such as
``ds_0003`` that points at a CSV file inside the run workspace. Handles keep the
tool signatures small (the LLM never has to pass molecule lists around) while
keeping every intermediate step on disk and inspectable after the run.
"""

from __future__ import annotations

import csv
import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Workspace:
    """A directory holding the intermediate tables of a single agent run."""

    root: Path
    _counter: itertools.count = field(default_factory=lambda: itertools.count(1), repr=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    def new_handle(self, prefix: str = "ds") -> str:
        return f"{prefix}_{next(self._counter):04d}"

    def path_for(self, handle: str) -> Path:
        return self.root / f"{handle}.csv"

    def save_table(
        self,
        rows: Sequence[dict[str, Any]],
        columns: Sequence[str] | None = None,
        prefix: str = "ds",
    ) -> str:
        """Write ``rows`` to a new handle and return the handle."""
        handle = self.new_handle(prefix)
        cols = list(columns) if columns else (list(rows[0].keys()) if rows else ["smiles"])
        with self.path_for(handle).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return handle

    def load_table(self, handle: str) -> list[dict[str, Any]]:
        """Read the rows behind ``handle``, converting numeric columns to float."""
        path = self.path_for(handle)
        if not path.exists():
            raise FileNotFoundError(f"unknown handle: {handle}")
        rows: list[dict[str, Any]] = []
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rows.append({k: _maybe_number(v) for k, v in row.items()})
        return rows

    def columns(self, handle: str) -> list[str]:
        rows = self.load_table(handle)
        return list(rows[0].keys()) if rows else []


def _maybe_number(value: str | None) -> Any:
    if value is None or value == "":
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    if number.is_integer() and "." not in value and "e" not in value.lower():
        return int(number)
    return number


_ACTIVE: Workspace | None = None


def set_workspace(workspace: Workspace) -> Workspace:
    global _ACTIVE
    _ACTIVE = workspace
    return workspace


def get_workspace() -> Workspace:
    """Return the active workspace, creating a default one on first use."""
    global _ACTIVE
    if _ACTIVE is None:
        _ACTIVE = Workspace(Path(".vs_agent_runs") / "default")
    return _ACTIVE


def iter_handles(handles: Iterable[str]) -> list[list[dict[str, Any]]]:
    ws = get_workspace()
    return [ws.load_table(h) for h in handles]
