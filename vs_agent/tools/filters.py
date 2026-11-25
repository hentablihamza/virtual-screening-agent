"""Drug-likeness filtering tool (Lipinski / Veber style)."""

from __future__ import annotations

from typing import Any

from vs_agent.chem import descriptors_for
from vs_agent.workspace import get_workspace


def filter_druglike(
    handle: str,
    max_mw: float = 500.0,
    max_logp: float = 5.0,
    max_hbd: int = 5,
    max_hba: int = 10,
    max_tpsa: float = 140.0,
    max_rotatable_bonds: int = 10,
    max_violations: int = 0,
) -> dict[str, Any]:
    """Keep compounds that pass Lipinski/Veber-style property filters.

    Each threshold is one rule. A compound is kept when the number of rules it
    breaks is at most ``max_violations`` (``0`` means every rule must pass, the
    usual Lipinski allowance is ``1``). Descriptors are computed on the fly when
    the table does not have them yet.

    Args:
        handle: Handle of the compound table to filter.
        max_mw: Molecular weight ceiling in Da.
        max_logp: Crippen logP ceiling.
        max_hbd: Hydrogen bond donor ceiling.
        max_hba: Hydrogen bond acceptor ceiling.
        max_tpsa: Topological polar surface area ceiling in A^2 (Veber).
        max_rotatable_bonds: Rotatable bond ceiling (Veber).
        max_violations: How many rules a compound may break and still be kept.

    Returns:
        A dict with the new ``handle``, ``n_input``, ``n_passed``, ``n_failed``,
        the ``thresholds`` applied and a per-rule ``violation_counts``.
    """
    ws = get_workspace()
    rows = ws.load_table(handle)
    rules = {
        "mw": ("mw", max_mw),
        "logp": ("logp", max_logp),
        "hbd": ("hbd", max_hbd),
        "hba": ("hba", max_hba),
        "tpsa": ("tpsa", max_tpsa),
        "rotatable_bonds": ("rotatable_bonds", max_rotatable_bonds),
    }
    violation_counts = {name: 0 for name in rules}
    kept: list[dict[str, Any]] = []
    for row in rows:
        enriched = dict(row)
        if "mw" not in enriched:
            desc = descriptors_for(str(row["smiles"]))
            if desc is None:
                continue
            enriched.update(desc)
        violations = 0
        for name, (col, limit) in rules.items():
            if float(enriched[col]) > limit:
                violations += 1
                violation_counts[name] += 1
        enriched["rule_violations"] = violations
        if violations <= max_violations:
            kept.append(enriched)

    columns = list(kept[0].keys()) if kept else list(rows[0].keys()) if rows else ["id", "smiles"]
    new_handle = ws.save_table(kept, columns, prefix="filt")
    return {
        "handle": new_handle,
        "n_input": len(rows),
        "n_passed": len(kept),
        "n_failed": len(rows) - len(kept),
        "thresholds": {
            "max_mw": max_mw,
            "max_logp": max_logp,
            "max_hbd": max_hbd,
            "max_hba": max_hba,
            "max_tpsa": max_tpsa,
            "max_rotatable_bonds": max_rotatable_bonds,
            "max_violations": max_violations,
        },
        "violation_counts": violation_counts,
    }
