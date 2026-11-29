#!/usr/bin/env python3
"""
The best of the three runs of the DuoHash benchmark in one folder, see results/README.md.

Reads run1.csv, run2.csv, and run3.csv of the folder, as the benchmark of the DuoHash fork writes
them, with the columns suite, case, benchmark, and ns_per_op, and writes best_of_3.csv next to
them: the same rows, in the order of run1.csv, each with the lowest ns_per_op of the three runs,
as written in that run. Stops if the runs do not have the same columns and the same rows.

Usage:
  python scripts/duohash_best_of_3.py results/Intel_Core_7_240H/GCC_15/DuoHash
"""

import csv
import sys
from pathlib import Path

COLUMNS = ["suite", "case", "benchmark", "ns_per_op"]
RUNS = ["run1.csv", "run2.csv", "run3.csv"]


def read_run(path):
    """The ns_per_op of each (suite, case, benchmark) of one run, as number and text, in the order
    of the file."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            sys.exit(f"{path}: columns {reader.fieldnames}, expected {COLUMNS}")
        rows = {}
        for row in reader:
            key = (row["suite"], row["case"], row["benchmark"])
            if key in rows:
                sys.exit(f"{path}: row {key} appears twice")
            rows[key] = (float(row["ns_per_op"]), row["ns_per_op"])
    return rows


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__.strip())
    folder = Path(sys.argv[1])
    runs = [read_run(folder / name) for name in RUNS]
    for name, run in zip(RUNS[1:], runs[1:]):
        if set(run) != set(runs[0]):
            sys.exit(f"{folder / name}: not the same rows as {folder / RUNS[0]}")
    with open(folder / "best_of_3.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for key in runs[0]:
            writer.writerow([*key, min(run[key] for run in runs)[1]])


if __name__ == "__main__":
    main()
