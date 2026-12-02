#!/usr/bin/env python3
"""Prints results/runs.jsonl as tables of two settings, so relationships between them stand out.

A setting is a config key (kernel_radius, seed, attempts_per_pixel) or a sorter flag such as
--cuda-anneal-temperature. Each cell is the mean score and the number of runs. There is one table per
combination of image size and all the other settings, except the seed.

  python tools/results_table.py --cuda-anneal-temperature --cuda-anneal-half-life
"""

import collections
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results" / "runs.jsonl"


def settings(record):
    config = dict(record["config"])
    flags = config.pop("sorter_flags")
    config.update(zip(flags[::2], flags[1::2]))
    config["size"] = f"{record['input']['width']}x{record['input']['height']}"
    return config


def order(value):
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    row_key, column_key = sys.argv[1:]

    tables = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(RESULTS) as f:
        for line in f:
            record = json.loads(line)
            config = settings(record)
            row, column = config.pop(row_key, "-"), config.pop(column_key, "-")
            config.pop("seed")
            tables[tuple(sorted(config.items()))][row, column].append(record["score"])

    for others, cells in tables.items():
        rows = sorted({row for row, _ in cells}, key=order)
        columns = sorted({column for _, column in cells}, key=order)
        print(" ".join(f"{key}={value}" for key, value in others))
        print(f"{row_key} \\ {column_key}")
        print("".join(f"{value:>16}" for value in ["", *map(str, columns)]))
        for row in rows:
            scores = [cells.get((row, column)) for column in columns]
            texts = [f"{sum(s) / len(s):.2f} ({len(s)})" if s else "" for s in scores]
            print("".join(f"{text:>16}" for text in [str(row), *texts]))
        print()


if __name__ == "__main__":
    main()
