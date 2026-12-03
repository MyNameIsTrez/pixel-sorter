#!/usr/bin/env python3
"""Multiresolution sorting: settles the large-scale layout on a small image first.

1. Takes an evenly spread sample of the input's colors and shuffles it into a smaller image.
2. Sorts that with annealing and a proportionally smaller radius.
3. Upscales the result bilinearly, which is only a map of which color belongs where.
4. Gives the input's real pixels to the map's positions by matching their order along a Hilbert curve through
   color space, so the histogram is unchanged.
5. Sorts the full image from there.

  python tools/multires.py input.npy output.npy --refine-attempts 130000000000
"""

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image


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


def color_order(colors):
    # Lab is stored as uint16, so the top 10 bits are plenty
    return np.argsort(hilbert_index(colors >> 6, 10), kind="stable")


def sort(args, input_path, output_path, radius, attempts, extra=()):
    command = [args.bin, str(input_path), str(output_path), "--kernel-radius", str(radius), "--seed", str(args.seed),
               "--max-attempted-swaps", str(attempts), "--seconds-between-saves", "1000000", *extra]
    if args.lightness_weight != 1:
        command += ["--cuda-lightness-weight", str(args.lightness_weight)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--bin", default="build/pixel-sorter-cuda")
    parser.add_argument("--kernel-radius", type=int, default=128)
    parser.add_argument("--factor", type=int, default=4, help="How many times narrower and lower the small image is (default: 4)")
    parser.add_argument("--small-radius", help="Kernel radius on the small image, or several separated by commas, run in turn with equal shares of the attempts (default: --kernel-radius divided by --factor)")
    parser.add_argument("--small-attempts", type=int, default=50_000_000_000)
    parser.add_argument("--small-temperature", type=float, default=1.6e7)
    parser.add_argument("--refine-attempts", type=int, default=130_000_000_000)
    parser.add_argument("--refine-temperature", type=float, default=0, help="Anneal the full size stage from this temperature (default: 0, greedy)")
    parser.add_argument("--lightness-weight", type=int, default=1, help="The sorter's --cuda-lightness-weight, for both stages (default: 1)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    start = time.monotonic()
    full = np.load(args.input)
    height, width, _ = full.shape
    flat = full.reshape(-1, 4)
    opaque = np.flatnonzero(flat[:, 3])
    if len(opaque) != len(flat):
        parser.error("images with transparent pixels aren't supported yet")
    ordered_colors = flat[color_order(flat[:, :3]), :3]

    small_height, small_width = height // args.factor, width // args.factor
    sample = ordered_colors[np.linspace(0, len(ordered_colors) - 1, small_height * small_width).astype(int)]
    np.random.default_rng(args.seed).shuffle(sample)
    small = np.empty((small_height, small_width, 4), np.uint16)
    small[..., :3] = sample.reshape(small_height, small_width, 3)
    small[..., 3] = flat[0, 3]

    with tempfile.TemporaryDirectory() as directory:
        small_path, sorted_path, start_path = (Path(directory) / name for name in ("small.npy", "sorted.npy", "start.npy"))
        np.save(small_path, small)
        # The temperature halves ten times over the run, so it ends close to greedy
        radii = str(args.small_radius or max(1, args.kernel_radius // args.factor)).split(",")
        attempts = args.small_attempts // len(radii)
        for i, radius in enumerate(radii):
            if i:
                sorted_path.replace(small_path)
            sort(args, small_path, sorted_path, int(radius), attempts,
                 ("--cuda-anneal-temperature", str(args.small_temperature), "--cuda-anneal-half-life", str(attempts / 10)))
        print(f"Sorted the small image after {time.monotonic() - start:.0f} s", flush=True)

        small = np.load(sorted_path)
        target = np.stack([
            np.asarray(Image.fromarray(small[..., c].astype(np.float32)).resize((width, height), Image.BILINEAR))
            for c in range(3)
        ], axis=-1).reshape(-1, 3).astype(np.uint16)
        result = flat.copy()
        result[color_order(target), :3] = ordered_colors
        np.save(start_path, result.reshape(full.shape))
        print(f"Placed the pixels after {time.monotonic() - start:.0f} s", flush=True)

        extra = ()
        if args.refine_temperature:
            extra = ("--cuda-anneal-temperature", str(args.refine_temperature),
                     "--cuda-anneal-half-life", str(args.refine_attempts / 10))
        sort(args, start_path, args.output, args.kernel_radius, args.refine_attempts, extra)
        print(f"Refined after {time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
