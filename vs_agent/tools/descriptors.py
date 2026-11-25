"""Descriptor calculation tool."""

from __future__ import annotations

from statistics import mean
from typing import Any

from vs_agent.chem import descriptors_for
from vs_agent.workspace import get_workspace

DESCRIPTOR_COLUMNS = ["mw", "logp", "tpsa", "hbd", "hba", "rotatable_bonds", "heavy_atoms"]


def compute_descriptors(handle: str) -> dict[str, Any]:
    """Compute RDKit physicochemical descriptors for every compound in a table.

    Adds molecular weight (``mw``), Crippen logP (``logp``), topological polar
    surface area (``tpsa``), hydrogen bond donors (``hbd``) and acceptors
    (``hba``), rotatable bond count and heavy atom count.

    Args:
        handle: Handle of the compound table, e.g. the output of ``load_smiles``.

    Returns:
        A dict with the new ``handle``, ``n_compounds``, the ``columns_added``
        and a ``summary`` of mean descriptor values.
    """
    ws = get_workspace()
    rows = ws.load_table(handle)
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        desc = descriptors_for(str(row["smiles"]))
        if desc is None:
            continue
        out_rows.append({**row, **desc})

    columns = list(rows[0].keys()) if rows else ["id", "smiles"]
    for col in DESCRIPTOR_COLUMNS:
        if col not in columns:
            columns.append(col)
    new_handle = ws.save_table(out_rows, columns, prefix="desc")
    summary = (
        {col: round(mean(float(r[col]) for r in out_rows), 2) for col in DESCRIPTOR_COLUMNS}
        if out_rows
        else {}
    )
    return {
        "handle": new_handle,
        "n_compounds": len(out_rows),
        "columns_added": DESCRIPTOR_COLUMNS,
        "summary": summary,
    }
