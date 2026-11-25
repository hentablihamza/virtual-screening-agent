"""Score one batch file. Entry point for both backends.

    python -m vs_agent.batch_worker --input batch_00001.csv --output batch_00001.out.csv

The local backend calls :func:`score_batch_file` in a worker process; the Slurm
array script calls this module from the command line, once per array task.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from vs_agent.scorers import get_scorer


def score_batch_file(input_path: str | Path, output_path: str | Path, scorer: str) -> int:
    """Score every compound in ``input_path`` and write ``id,smiles,demo_score``."""
    score = get_scorer(scorer)
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with (
        input_path.open(newline="", encoding="utf-8") as src,
        output_path.open("w", newline="", encoding="utf-8") as dst,
    ):
        writer = csv.DictWriter(dst, fieldnames=["id", "smiles", "demo_score"])
        writer.writeheader()
        for row in csv.DictReader(src):
            writer.writerow(
                {
                    "id": row["id"],
                    "smiles": row["smiles"],
                    "demo_score": score(row["smiles"]),
                }
            )
            n += 1
    return n


def _score_batch_star(args: tuple[str, str, str]) -> int:
    return score_batch_file(*args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score one batch of compounds.")
    parser.add_argument("--input", required=True, help="batch CSV with id,smiles columns")
    parser.add_argument("--output", required=True, help="where to write the scored CSV")
    parser.add_argument("--scorer", default="demo_descriptor", help="registered scorer name")
    args = parser.parse_args(argv)
    n = score_batch_file(args.input, args.output, args.scorer)
    print(f"scored {n} compounds -> {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
