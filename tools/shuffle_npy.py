#!/usr/bin/env python3
"""Shuffles the opaque pixels of a sorter input .npy with a seed, to make reproducible noise.

Example: python tools/shuffle_npy.py 1 input_npy/1080x2340_palette.npy build/noise_1.npy
"""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seed", type=int)
    parser.add_argument("input_npy", type=Path)
    parser.add_argument("output_npy", type=Path)
    args = parser.parse_args()

    image = np.load(args.input_npy)
    opaque = image[:, :, 3] != 0

    shuffled = image.copy()
    pixels = image[opaque]
    np.random.default_rng(args.seed).shuffle(pixels)
    shuffled[opaque] = pixels

    args.output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_npy, shuffled)


if __name__ == "__main__":
    main()
