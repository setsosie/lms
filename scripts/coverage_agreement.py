#!/usr/bin/env python3
"""Compare a run's coverage reads with human (D4) grades, part by part.

Each verified artifact of a run carries the model's read of which parts of its
statement the code covers. This prints how often that read agrees with D4's
grade of the same artifact, per part, then each artifact's read beside its
grade, every disagreement, and every artifact that could not be compared.

The D4 file maps an artifact id to its graded parts:

    {"CategoryFibredInGroupoids-2b8ce286":
        {"opening": true, "(1)": false, "(2)": true}}

Usage:
    uv run python scripts/coverage_agreement.py \
        --run experiments/<run> --d4 references/d4_coverage.json
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from lms.artifacts import ArtifactLibrary
from lms.coverage import coverage_marks

_WORD = {True: "covered", False: "missing"}


def report(run_dir: Path, d4: dict[str, dict[str, bool]]) -> list[str]:
    """The lines of the agreement report for the run saved in `run_dir`."""
    agree: Counter[str] = Counter()
    graded: Counter[str] = Counter()
    reads: list[str] = []
    differ: list[str] = []
    skipped: list[str] = []
    for artifact in ArtifactLibrary.load(run_dir / "artifacts.json").get_verified():
        name = f"{artifact.stacks_tag} {re.sub(r'-[0-9a-f]{8}$', '', artifact.id)}"
        read, grade = artifact.coverage, d4.get(artifact.id)
        if read is None:
            skipped.append(f"{name}: not read by the model")
        elif grade is None:
            skipped.append(f"{name}: no D4 grade")
        elif set(read) != set(grade):
            parts = f"model: {', '.join(read)}; D4: {', '.join(grade)}"
            skipped.append(f"{name}: parts differ ({parts})")
        else:
            grade = {label: grade[label] for label in read}
            reads.append(
                f"{name}: model {coverage_marks(read)} | D4 {coverage_marks(grade)}"
            )
            for label, covered in read.items():
                graded[label] += 1
                agree[label] += covered == grade[label]
                if covered != grade[label]:
                    differ.append(
                        f"{name} {label}: model {_WORD[covered]}, "
                        f"D4 {_WORD[grade[label]]}"
                    )
    lines = [f"Coverage, the model's read against D4: {len(reads)} compared"]
    lines += [f"  {label:<8} {agree[label]}/{total}" for label, total in graded.items()]
    for title, rows in (
        ("Reads", reads),
        ("Disagreements", differ),
        ("Not compared", skipped),
    ):
        lines += ["", f"{title} ({len(rows)})", *(f"  {row}" for row in rows)]
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="a run's folder")
    parser.add_argument("--d4", type=Path, required=True, help="D4 coverage grades")
    args = parser.parse_args(argv)
    print("\n".join(report(args.run, json.loads(args.d4.read_text()))))


if __name__ == "__main__":
    main()
