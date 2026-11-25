"""Input and output tools: read a compound file, write the final table."""

from __future__ import annotations

import csv
import datetime as _dt
import json
from pathlib import Path
from typing import Any

from vs_agent import __version__
from vs_agent.chem import standardize
from vs_agent.workspace import get_workspace


def load_smiles(path: str, smiles_column: str = "smiles", id_column: str = "id") -> dict[str, Any]:
    """Load a compound file and standardize the structures with RDKit.

    Accepts a whitespace/tab separated ``.smi`` file (SMILES first, optional id
    second) or a ``.csv`` file with a SMILES column. Structures are parsed with
    RDKit, reduced to their largest fragment, neutralized and canonicalized;
    molecules RDKit cannot parse are dropped and counted.

    Args:
        path: Path to the ``.smi`` or ``.csv`` file to read.
        smiles_column: Column holding SMILES, for ``.csv`` input only.
        id_column: Column holding compound identifiers, for ``.csv`` input only.

    Returns:
        A dict with ``handle`` (use it as the input of the next tool),
        ``n_input``, ``n_valid`` and ``n_invalid``.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"compound file not found: {path}")

    raw: list[tuple[str, str]] = []
    if src.suffix.lower() == ".csv":
        with src.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or smiles_column not in reader.fieldnames:
                raise ValueError(
                    f"column '{smiles_column}' not found in {path}; available: {reader.fieldnames}"
                )
            for i, row in enumerate(reader, start=1):
                raw.append((row[smiles_column], row.get(id_column) or f"cmpd_{i:05d}"))
    else:
        with src.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                smi = parts[0]
                if smi.lower() in {"smiles", "smi"}:
                    continue
                name = parts[1] if len(parts) > 1 else f"cmpd_{i:05d}"
                raw.append((smi, name))

    rows: list[dict[str, Any]] = []
    n_invalid = 0
    for smi, name in raw:
        canonical = standardize(smi)
        if canonical is None:
            n_invalid += 1
            continue
        rows.append({"id": name, "smiles": canonical, "input_smiles": smi})

    ws = get_workspace()
    handle = ws.save_table(rows, ["id", "smiles", "input_smiles"], prefix="ds")
    return {
        "handle": handle,
        "n_input": len(raw),
        "n_valid": len(rows),
        "n_invalid": n_invalid,
        "source_file": str(src),
    }


def write_results(handle: str, output_path: str, top_n: int = 0) -> dict[str, Any]:
    """Write a compound table to CSV together with a provenance sidecar.

    Args:
        handle: Handle of the table to write.
        output_path: Destination ``.csv`` path.
        top_n: Write only the first ``top_n`` rows; ``0`` writes all of them.

    Returns:
        A dict with ``output_path``, ``provenance_path``, ``n_rows`` and the
        written ``columns``.
    """
    ws = get_workspace()
    rows = ws.load_table(handle)
    if top_n and top_n > 0:
        rows = rows[:top_n]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0].keys()) if rows else ["id", "smiles"]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    provenance = {
        "written_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "vs_agent_version": __version__,
        "source_handle": handle,
        "workspace": str(ws.root),
        "n_rows": len(rows),
        "columns": columns,
        "note": (
            "Any 'demo_score' column comes from vs_agent's demo scorer, a "
            "descriptor heuristic. It is not an affinity prediction."
        ),
    }
    prov_path = out.with_suffix(out.suffix + ".provenance.json")
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return {
        "output_path": str(out),
        "provenance_path": str(prov_path),
        "n_rows": len(rows),
        "columns": columns,
    }
