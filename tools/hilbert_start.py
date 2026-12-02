#!/usr/bin/env python3
"""Rearranges the opaque pixels of a sorter input so that colors close along a 3D Hilbert curve in Lab space
are close along a 2D Hilbert curve over the image. The output has the same pixel histogram, so it is a valid
(and much better than random) starting point for the sorters.

  python tools/hilbert_start.py input.npy output.npy
"""

import sys

import numpy as np


def hilbert_index(coords, bits):
    """The Hilbert curve index of integer points (n x dimensions), using Skilling's transpose algorithm."""
    x = coords.astype(np.uint64).T.copy()
    dims = len(x)
    q = np.uint64(1 << (bits - 1))
    while q > 1:
        p = q - np.uint64(1)
        for i in range(dims):
            has = (x[i] & q) != 0
            t = np.where(has, np.uint64(0), (x[0] ^ x[i]) & p)
            x[0] ^= np.where(has, p, t)
            x[i] ^= t
        q >>= np.uint64(1)
    for i in range(1, dims):
        x[i] ^= x[i - 1]
    t = np.zeros_like(x[0])
    q = np.uint64(1 << (bits - 1))
    while q > 1:
        t ^= np.where((x[dims - 1] & q) != 0, q - np.uint64(1), np.uint64(0))
        q >>= np.uint64(1)
    x ^= t
    index = np.zeros_like(x[0])
    for bit in range(bits - 1, -1, -1):
        for i in range(dims):
            index = (index << np.uint64(1)) | ((x[i] >> np.uint64(bit)) & np.uint64(1))
    return index


def main():
    pixels = np.load(sys.argv[1])
    height, width, _ = pixels.shape
    flat = pixels.reshape(-1, 4).copy()
    positions = np.flatnonzero(flat[:, 3])

    # Lab is stored as uint16, so the top 10 bits are plenty
    colors = flat[positions, :3]
    color_order = np.argsort(hilbert_index(colors >> 6, 10), kind="stable")

    bits = max(width, height).bit_length()
    xy = np.stack([positions % width, positions // width], axis=1)
    position_order = np.argsort(hilbert_index(xy, bits), kind="stable")

    result = flat.copy()
    result[positions[position_order], :3] = colors[color_order]
    np.save(sys.argv[2], result.reshape(pixels.shape))


if __name__ == "__main__":
    main()
