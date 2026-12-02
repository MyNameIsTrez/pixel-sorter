#!/usr/bin/env python3
"""Runs a sorter for a number of seconds, judges every frame it saved, and plots the scores over time.

The results are in build/bench/<name>/: run_frames.csv and the frames, log.txt, and progress.svg.

Examples:
  python tools/bench.py cpu
  python tools/bench.py cuda --bin build/pixel-sorter-cuda --seconds 120 --target 107
  python tools/bench.py cuda --bin build/pixel-sorter-cuda -- --cuda-block-pairing 0

Everything after -- is passed to the sorter. To put several runs in one graph, use tools/plot_progress.py.
"""

import argparse
import signal
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="Names the run, so its files go in build/bench/<name>/")
    parser.add_argument("--bin", default="build/pixel-sorter", help="The sorter to run (default: build/pixel-sorter)")
    parser.add_argument("--input", default="input_npy/1080x2340_palette.npy")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--save-seconds", type=float, default=2, help="How often a frame is saved and later judged (default: 2)")
    parser.add_argument("--kernel-radius", type=int, default=128)
    parser.add_argument("--target", type=float, help="Also report how long the sorter took to get below this score")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log", action="store_true", help="Plot with logarithmic axes")
    # argparse can't take flags of another program after "--", once options came after the name, so split there first
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    sorter_args = argv[split + 1:]

    out_dir = Path("build/bench") / args.name
    for old in out_dir.glob("*") if out_dir.exists() else []:
        old.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    command = [
        args.bin, args.input, str(out_dir / "run.npy"),
        "--no-overwriting-output", "--seconds-between-saves", str(args.save_seconds),
        "--kernel-radius", str(args.kernel_radius), "--seed", str(args.seed), *sorter_args,
    ]
    print("Running:", " ".join(command))
    with open(out_dir / "log.txt", "w") as log:
        sorter = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            sorter.wait(timeout=args.seconds)
        except subprocess.TimeoutExpired:
            # Ctrl+C makes the sorter save its last frame and exit
            sorter.send_signal(signal.SIGINT)
            sorter.wait()

    plot = [
        sys.executable, str(Path(__file__).parent / "plot_progress.py"),
        "--input", args.input, "--output", str(out_dir / "progress.svg"), "--kernel-radius", str(args.kernel_radius),
        f"{args.name}={out_dir / 'run_frames.csv'}",
    ]
    if args.target is not None:
        plot += ["--target", str(args.target)]
    if args.log:
        plot += ["--log"]
    subprocess.run(plot, check=True)


if __name__ == "__main__":
    main()
