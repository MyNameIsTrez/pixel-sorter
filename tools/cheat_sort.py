#!/usr/bin/env python3
"""Sorts an image with hacks that a naive score could be fooled by, to prove that build/judge can't be.

Every mode only moves pixels around, so the histogram stays the same and `build/judge --reference` accepts the
result. What the judge must show is that none of them beat the real stochastic sorters on noise.

  hex      sorts all pixels globally by their color value, in reading order
  lightness  sorts all pixels globally by lightness first, in reading order
  snake    sorts all pixels globally by lightness first, and lays them out left to right on even rows and right
           to left on odd rows, so consecutive pixels in the order are always adjacent
  hilbert  sorts all pixels globally by lightness first, and lays them out along a Hilbert curve, so pixels
           that are close in the order are also close in the image, which is the strongest cheat here
  tiles N  sorts the pixels of every N x N tile on their own by color, in reading order, which is local
           optimization that never moves a pixel across a tile border

Example: python tools/cheat_sort.py tiles 256 input_npy/2560x1600_palette_shuffled.npy output_npy/cheat.npy
"""

import argparse

import numpy as np


def sort_pixels(pixels, key_channels):
    # np.lexsort sorts by its last key first
    order = np.lexsort([pixels[:, c] for c in reversed(key_channels)])
    return pixels[order]


def hilbert_index(x, y, order):
    """The distance along a Hilbert curve of a 2^order x 2^order grid, vectorized over x and y."""
    n = 1 << order
    x = x.copy()
    y = y.copy()
    d = np.zeros_like(x)
    s = n // 2
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64)
        ry = ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        # Rotate the quadrant so that the curve continues correctly
        flip = (ry == 0) & (rx == 1)
        x = np.where(flip, n - 1 - x, x)
        y = np.where(flip, n - 1 - y, y)
        swap = ry == 0
        x, y = np.where(swap, y, x), np.where(swap, x, y)
        s //= 2
    return d


def get_layout_order(mode, width, height):
    """The flat pixel indices in the order that the sorted pixels get placed in."""
    ys, xs = np.mgrid[0:height, 0:width]
    if mode == "snake":
        xs = np.where(ys % 2 == 1, width - 1 - xs, xs)
        return (ys * width + xs).ravel()
    order = max(1, int(np.ceil(np.log2(max(width, height)))))
    keys = hilbert_index(xs.ravel().astype(np.int64), ys.ravel().astype(np.int64), order)
    return np.argsort(keys, kind="stable")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["hex", "lightness", "snake", "hilbert", "tiles"])
    parser.add_argument("tile_size", type=int, nargs="?", help="N for the tiles mode")
    parser.add_argument("input_npy")
    parser.add_argument("output_npy")
    args = parser.parse_args()

    if args.mode == "tiles" and args.tile_size is None:
        parser.error("the tiles mode needs N: tiles N in.npy out.npy")

    image = np.load(args.input_npy)
    height, width = image.shape[:2]
    result = image.copy()

    if args.mode == "tiles":
        for y in range(0, height, args.tile_size):
            for x in range(0, width, args.tile_size):
                tile = image[y : y + args.tile_size, x : x + args.tile_size]
                result[y : y + args.tile_size, x : x + args.tile_size] = sort_pixels(tile.reshape(-1, 4), [0, 1, 2]).reshape(tile.shape)
    elif args.mode in ("snake", "hilbert"):
        if (image[:, :, 3] == 0).any():
            parser.error(f"the {args.mode} mode doesn't support transparent images")
        layout = get_layout_order(args.mode, width, height)
        flat = result.reshape(-1, 4)
        flat[layout] = sort_pixels(image.reshape(-1, 4), [0, 1, 2])
    else:
        # The alpha stays with its position, like in the sorters, so only the opaque pixels move
        opaque = image[:, :, 3] != 0
        # hex orders by the last channel first, like reading a color as 0xLLAABB read backwards; lightness by L first
        key_channels = [2, 1, 0] if args.mode == "hex" else [0, 1, 2]
        result[opaque] = sort_pixels(image[opaque], key_channels)
        result[:, :, 3] = image[:, :, 3]

    np.save(args.output_npy, result)


if __name__ == "__main__":
    main()
