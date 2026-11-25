"""Diversity selection with RDKit sphere exclusion (LeaderPicker)."""

from __future__ import annotations

from typing import Any

from rdkit import DataStructs
from rdkit.SimDivFilters import rdSimDivPickers

from vs_agent.chem import fingerprint
from vs_agent.workspace import get_workspace


def cluster_diverse(handle: str, n: int = 50, similarity_threshold: float = 0.65) -> dict[str, Any]:
    """Pick a structurally diverse subset with RDKit sphere exclusion.

    Uses ``LeaderPicker`` on Morgan (ECFP4-like, radius 2, 2048 bit)
    fingerprints: compounds are visited in the order of the input table, each
    pick claims a sphere of radius ``1 - similarity_threshold`` in Tanimoto
    distance, and anything inside an existing sphere is skipped. Feed it a table
    already ranked by score and you get diverse representatives of the top of
    the list.

    Args:
        handle: Handle of the compound table, ideally already ranked.
        n: How many diverse compounds to return.
        similarity_threshold: Two compounds above this Tanimoto similarity count
            as redundant; lower values give more diversity and fewer picks.

    Returns:
        A dict with the new ``handle``, ``n_selected``, ``n_input``, the
        ``similarity_threshold`` used and the ``mean_pairwise_similarity`` of
        the picked set.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 0.0 < similarity_threshold < 1.0:
        raise ValueError("similarity_threshold must be between 0 and 1")

    ws = get_workspace()
    rows = ws.load_table(handle)
    fps, kept_rows = [], []
    for row in rows:
        fp = fingerprint(str(row["smiles"]))
        if fp is None:
            continue
        fps.append(fp)
        kept_rows.append(row)

    if not fps:
        new_handle = ws.save_table([], ["id", "smiles"], prefix="div")
        return {
            "handle": new_handle,
            "n_selected": 0,
            "n_input": len(rows),
            "similarity_threshold": similarity_threshold,
            "mean_pairwise_similarity": None,
        }

    picker = rdSimDivPickers.LeaderPicker()
    distance_threshold = 1.0 - similarity_threshold
    indices = list(picker.LazyBitVectorPick(fps, len(fps), distance_threshold, min(n, len(fps))))
    picked = [kept_rows[i] for i in indices[:n]]

    picked_fps = [fps[i] for i in indices[:n]]
    sims: list[float] = []
    for i in range(len(picked_fps)):
        if i + 1 < len(picked_fps):
            sims.extend(DataStructs.BulkTanimotoSimilarity(picked_fps[i], picked_fps[i + 1 :]))
    mean_sim = round(sum(sims) / len(sims), 3) if sims else None

    columns = list(picked[0].keys()) if picked else ["id", "smiles"]
    new_handle = ws.save_table(picked, columns, prefix="div")
    return {
        "handle": new_handle,
        "n_selected": len(picked),
        "n_input": len(rows),
        "similarity_threshold": similarity_threshold,
        "mean_pairwise_similarity": mean_sim,
    }
