#!/usr/bin/env python3
"""Export the homogenized Samples worksheet to CSV without changing row order."""

import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    workbook = load_workbook(args.workbook, read_only=True, data_only=True)
    try:
        rows = list(workbook["Samples"].values)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        staged = args.output.with_suffix(".csv.tmp")
        with staged.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)
        with staged.open(encoding="utf-8", newline="") as stream:
            exported = list(csv.reader(stream))
        expected = [["" if v is None else str(v) for v in row] for row in rows]
        if exported != expected:
            raise ValueError("CSV export differs from Samples worksheet")
        staged.replace(args.output)
        print(f"Exported and verified {len(rows) - 1} samples: {args.output}")
    finally:
        workbook.close()


if __name__ == "__main__":
    main()
