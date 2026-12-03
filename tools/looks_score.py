#!/usr/bin/env python3
"""A score fitted to the owner's rankings of 4096x4096 results (RESEARCH.md), lower is better.

Mostly "standout": how much areas differ from their wider surroundings. The image is averaged over 8x8 blocks, a
Gaussian blur of sigma 256 image pixels is subtracted from one of sigma 64, and the root mean square is taken with
lightness counted twice. A shuffled image has no such areas, so 0.05 times the squared difference from the box mean
at radius 128 (every 4th pixel) is added to demand that the image is sorted.

  python tools/looks_score.py sorted.npy [more.npy ...]
"""

import sys

import numpy as np
from scipy import ndimage

STEP = 4
BLOCK = 8


def standout(lab):
    height, width = lab.shape[0] // BLOCK, lab.shape[1] // BLOCK
    blocks = lab[: height * BLOCK, : width * BLOCK].reshape(height, BLOCK, width, BLOCK, 3).mean((1, 3))
    band = ndimage.gaussian_filter(blocks, (64 / BLOCK, 64 / BLOCK, 0)) - ndimage.gaussian_filter(blocks, (256 / BLOCK, 256 / BLOCK, 0))
    return float(np.sqrt(np.mean(4 * band[..., 0] ** 2 + band[..., 1] ** 2 + band[..., 2] ** 2)))


def box_error(lab, radius):
    """Mean squared difference from the box mean, clipped at the edges, on every STEP-th pixel."""
    lab = lab[::STEP, ::STEP]
    size = 2 * (radius // STEP) + 1
    count = ndimage.uniform_filter(np.ones(lab.shape[:2], np.float32), size, mode="constant")
    return float(sum(np.mean((lab[..., c] - ndimage.uniform_filter(lab[..., c], size, mode="constant") / count) ** 2) for c in range(3)))


def looks_score(path):
    lab = np.load(path)[..., :3].astype(np.float32) / 300
    return standout(lab) + 0.05 * box_error(lab, 128)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(f"{path},{looks_score(path):.3f}")
