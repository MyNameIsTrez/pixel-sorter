#!/usr/bin/env python3
"""Sorts the same image while comparing colors in different color spaces, and writes the results as PNGs.

Each PNG is a rearrangement of exactly the input's pixels. The sorter only sees three numbers per pixel, so the input is
written in the chosen color space, and the sorted numbers are mapped back to the original RGB pixels.

Examples:
  python tools/colorspace.py noise media/noise.png
  python tools/colorspace.py sort media/noise.png media --seconds 60
"""

import argparse
import signal
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2lab


def srgb_to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def oklab(rgb):
    """https://bottosson.github.io/posts/oklab/"""
    lms = srgb_to_linear(rgb) @ np.array([
        [0.4122214708, 0.2119034982, 0.0883024597],
        [0.5363325363, 0.6806995451, 0.2817188376],
        [0.0514459929, 0.1073969566, 0.6299787005],
    ])
    return np.cbrt(lms) @ np.array([
        [0.2104542553, 1.9779984951, 0.0259040371],
        [0.7936177850, -2.4285922050, 0.7827717662],
        [-0.0040720468, 0.4505937099, -0.8086757660],
    ])


# Every space becomes uint16 with one scale for all three channels, so that distances keep their proportions
SPACES = {
    "rgb": lambda rgb: rgb * 255 * 82,
    "cielab": lambda rgb: (rgb2lab(rgb) + 128) * 82,
    "oklab": lambda rgb: (oklab(rgb) + 0.5) * 20000,
}


def keys(codes):
    codes = codes.reshape(-1, 3).astype(np.uint64)
    return (codes[:, 0] << 32) | (codes[:, 1] << 16) | codes[:, 2]


def sort_in(space, pixels, args, directory):
    codes = np.rint(SPACES[space](pixels / 255)).astype(np.uint16)
    alpha = np.full((*codes.shape[:2], 1), 255, np.uint16)
    np.save(directory / "in.npy", np.concatenate([codes, alpha], axis=2))

    sorter = subprocess.Popen(
        [args.bin, str(directory / "in.npy"), str(directory / "out.npy"), "--kernel-radius", str(args.kernel_radius),
         "--seed", str(args.seed), "--seconds-between-saves", "100000"],
        stdout=subprocess.DEVNULL,
    )
    try:
        sorter.wait(timeout=args.seconds)
    except subprocess.TimeoutExpired:
        sorter.send_signal(signal.SIGINT)
        sorter.wait()
    out_codes = np.load(directory / "out.npy")[..., :3]

    # The n-th smallest sorted code belongs to the pixel with the n-th smallest input code
    in_keys, out_keys = keys(codes), keys(out_codes)
    in_order, out_order = np.argsort(in_keys, kind="stable"), np.argsort(out_keys, kind="stable")
    if not np.array_equal(in_keys[in_order], out_keys[out_order]):
        raise SystemExit("The sorter's output isn't a rearrangement of its input")
    result = np.empty_like(pixels.reshape(-1, 3))
    result[out_order] = pixels.reshape(-1, 3)[in_order]
    return result.reshape(pixels.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    noise = commands.add_parser("noise", help="writes a PNG of uniformly random RGB colors")
    noise.add_argument("output")
    noise.add_argument("--size", type=int, default=1024)
    noise.add_argument("--seed", type=int, default=1)

    sort = commands.add_parser("sort", help="writes sorted_<space>.png for every color space")
    sort.add_argument("input")
    sort.add_argument("output_directory")
    sort.add_argument("--bin", default="build/pixel-sorter-cuda")
    sort.add_argument("--seconds", type=float, default=60)
    # The same fraction of a 1024 pixel wide image as the default radius of 128 is of a 4096 pixel wide one
    sort.add_argument("--kernel-radius", type=int, default=32)
    sort.add_argument("--seed", type=int, default=1)

    args = parser.parse_args()
    if args.command == "noise":
        rgb = np.random.default_rng(args.seed).integers(0, 256, (args.size, args.size, 3), np.uint8)
        Image.fromarray(rgb).save(args.output)
        return

    pixels = np.array(Image.open(args.input).convert("RGB"))
    with tempfile.TemporaryDirectory() as directory:
        for space in SPACES:
            result = sort_in(space, pixels, args, Path(directory))
            Image.fromarray(result).save(Path(args.output_directory) / f"sorted_{space}.png", optimize=True)
            print(f"Wrote sorted_{space}.png")


if __name__ == "__main__":
    main()
