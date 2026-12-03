#!/usr/bin/env python3
"""A score fitted to the owner's rankings of 4096x4096 results (RESEARCH.md), lower is better.

Squared difference from the box mean at radius 128 with lightness counted 6 times, plus 0.07 times the same at
radius 512 with lightness counted 4 times.
Computed on every 4th pixel in each direction, so it is close to but not equal to build/judge.

  python tools/looks_score.py sorted.npy [more.npy ...]
"""

import sys

import numpy as np
from scipy import ndimage

STEP = 4


def errors(lab, radius):
    """Mean squared lightness error and color (a and b) error against the box mean, clipped at the edges."""
    size = 2 * (radius // STEP) + 1
    count = ndimage.uniform_filter(np.ones(lab.shape[:2], np.float32), size, mode="constant")
    channels = [np.mean((lab[..., c] - ndimage.uniform_filter(lab[..., c], size, mode="constant") / count) ** 2) for c in range(3)]
    return float(channels[0]), float(channels[1] + channels[2])


def looks_score(path):
    lab = np.load(path, mmap_mode="r")[::STEP, ::STEP, :3].astype(np.float32) / 300
    lightness_128, color_128 = errors(lab, 128)
    lightness_512, color_512 = errors(lab, 512)
    return 6 * lightness_128 + color_128 + 0.07 * (4 * lightness_512 + color_512)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(f"{path},{looks_score(path):.3f}")
