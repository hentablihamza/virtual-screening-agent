#!/usr/bin/env python3
"""Build the bundled example dataset from RDKit's public NCI subset.

Provenance: RDKit ships a sample of the NCI Open Database (public domain, US
National Cancer Institute) at ``rdkit/Data/NCI/first_5K.smi``. This script takes
a deterministic, evenly spaced sample of that file, standardizes each structure,
drops anything RDKit cannot parse, and writes the result to
``data/example/example_compounds.smi``.

    python scripts/make_example_dataset.py --n 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rdkit import RDConfig

from vs_agent.chem import standardize

SOURCE = Path(RDConfig.RDDataDir) / "NCI" / "first_5K.smi"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=300, help="how many compounds to keep")
    parser.add_argument("--out", default="data/example/example_compounds.smi")
    args = parser.parse_args()

    lines = [line.strip() for line in SOURCE.read_text().splitlines() if line.strip()]
    stride = max(1, len(lines) // (args.n * 2))
    kept: list[tuple[str, str]] = []
    for index in range(0, len(lines), stride):
        parts = lines[index].split()
        canonical = standardize(parts[0])
        if canonical is None:
            continue
        name = f"NCI_{parts[1]}" if len(parts) > 1 else f"NCI_{index:05d}"
        kept.append((canonical, name))
        if len(kept) >= args.n:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        fh.write("# vs-agent example dataset\n")
        fh.write("# source: NCI Open Database sample bundled with RDKit (public domain)\n")
        fh.write("# regenerate with: python scripts/make_example_dataset.py\n")
        for smiles, name in kept:
            fh.write(f"{smiles}\t{name}\n")
    print(f"wrote {len(kept)} compounds to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
