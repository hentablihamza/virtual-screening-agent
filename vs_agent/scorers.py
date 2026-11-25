"""Pluggable scoring functions.

The scorer shipped with this repository is a **demo scorer**: a transparent
descriptor heuristic. It exists so the pipeline, the batching backends and the
agent loop can be run end to end with public data and no proprietary model. It
is *not* an affinity predictor and its output must not be read as a predicted
potency.

Plugging in a real scorer is one function: write ``score(smiles) -> float`` and
register it with :func:`register_scorer`.
"""

from __future__ import annotations

from collections.abc import Callable

from rdkit import Chem
from rdkit.Chem import QED

Scorer = Callable[[str], float]

_REGISTRY: dict[str, Scorer] = {}


def register_scorer(name: str, fn: Scorer) -> None:
    """Register a scoring function under ``name``."""
    _REGISTRY[name] = fn


def get_scorer(name: str) -> Scorer:
    if name not in _REGISTRY:
        raise KeyError(f"unknown scorer '{name}'; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available_scorers() -> list[str]:
    return sorted(_REGISTRY)


def demo_descriptor_score(smiles: str) -> float:
    """Demo scorer: RDKit QED with a small heavy-atom-size preference.

    ``0.8 * QED + 0.2 * size_term`` where ``size_term`` peaks for molecules of
    roughly 22 heavy atoms and decays linearly away from it. Deterministic,
    bounded to [0, 1], and purely a stand-in for a real scoring model.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    qed = float(QED.qed(mol))
    heavy = mol.GetNumHeavyAtoms()
    size_term = max(0.0, 1.0 - abs(heavy - 22) / 22.0)
    return round(0.8 * qed + 0.2 * size_term, 4)


def random_baseline_score(smiles: str) -> float:
    """Deterministic pseudo-random baseline, seeded from the SMILES string.

    Useful as the honest "no signal" control when comparing scorers.
    """
    import hashlib

    digest = hashlib.sha256(smiles.encode("utf-8")).digest()
    return round(int.from_bytes(digest[:4], "big") / 2**32, 4)


register_scorer("demo_descriptor", demo_descriptor_score)
register_scorer("random_baseline", random_baseline_score)
