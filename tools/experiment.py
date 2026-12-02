#!/usr/bin/env python3
"""Runs the sorter once, judges the output, and appends one JSON line to results/runs.jsonl for autotuners.

Example, with sorter flags after "--":
  python tools/experiment.py input.npy --kernel-radius 16 --seed 1 --attempts-per-pixel 80000 -- \
      --cuda-anneal-temperature 3000000 --cuda-anneal-half-life 2621440000

Each record holds the config, the score and the hashes of the sources that produced it, so a reader can tell
how out of date it is (compare them with source_hashes()).
"""

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# The files that can change a score or a run time
SOURCES = ["src/cuda/cuda_sorter.cu", "src/run.cpp", "src/score.cpp", "src/judge/main.cpp", "CMakeLists.txt"]
RESULTS = ROOT / "results" / "runs.jsonl"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:16]


def source_hashes():
    return {name: sha256(ROOT / name) for name in SOURCES}


def output_of(*command):
    return subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--kernel-radius", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--attempts-per-pixel", type=int, required=True)
    # Everything after "--" goes to the sorter
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    sorter_flags = argv[split + 1:]

    # So the binary matches the hashed sources
    output_of("cmake", "--build", "build", "--parallel", "4")

    height, width = np.load(args.input, mmap_mode="r").shape[:2]
    input_path = args.input.resolve()
    with tempfile.TemporaryDirectory(dir=input_path.parent) as directory:
        output = Path(directory) / "output.npy"
        start = time.monotonic()
        output_of("build/pixel-sorter-cuda", str(input_path), str(output),
                  "-k", str(args.kernel_radius), "--seed", str(args.seed),
                  "--max-attempted-swaps", str(width * height * args.attempts_per_pixel),
                  "--seconds-between-saves", "100000", *sorter_flags)
        seconds = time.monotonic() - start
        judged = output_of("build/judge", "--reference", str(input_path), str(output),
                           "--kernel-radius", str(args.kernel_radius))

    record = {
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "commit": output_of("git", "rev-parse", "--short", "HEAD"),
        "sources": source_hashes(),
        "gpu": output_of("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
        "input": {"width": width, "height": height, "sha256": sha256(input_path)},
        "config": {
            "kernel_radius": args.kernel_radius,
            "seed": args.seed,
            "attempts_per_pixel": args.attempts_per_pixel,
            "sorter_flags": sorter_flags,
        },
        "seconds": round(seconds, 3),
        "score": float(judged.rsplit(",", 1)[1]),
    }
    RESULTS.parent.mkdir(exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
