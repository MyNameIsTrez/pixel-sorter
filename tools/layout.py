#!/usr/bin/env python3
"""Combines layout maps, and renders a wallpaper from one.

A map is a small square .npy of colors (96x96x3, the sorter's color encoding) saying roughly where each color should go.
It only decides the starting arrangement: every one of the evenly spread input colors is still used exactly once.

  python tools/layout.py combine BASE.npy OTHER.npy OUT.npy --region LEFT TOP RIGHT BOTTOM [--softness 0.05]
      takes OTHER inside the region (fractions of the image, from the top left) and BASE outside it
  python tools/layout.py render MAP.npy OUT_DIR [--width 2560] [--sigma 1.2]
      writes OUT_DIR/final.png at 16:10: places the colors, sorts, runs the grain pass and checks the pixels
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import dither_prototype
from multires import color_order

BUILD = Path(__file__).resolve().parent.parent / "build"


def combine(base, other, region, softness):
    """Blends two maps with a weight that is 1 inside the region, with logistic edges softness wide."""
    n = len(base)
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n
    step = lambda t: 1 / (1 + np.exp(-t / softness))
    left, top, right, bottom = region
    weight = np.ones((n, n))
    # An edge of the region on the border of the image stays hard on
    for inside, at_border in ((x - left, left <= 0), (right - x, right >= 1), (y - top, top <= 0), (bottom - y, bottom >= 1)):
        if not at_border:
            weight *= step(inside)
    weight = weight[..., None].astype(np.float32)
    return (1 - weight) * base.astype(np.float32) + weight * other.astype(np.float32)


def place(pixels, color_map, jitter, seed, leaf):
    """Hands every pixel to a position whose target color is near its own, by halving both by color again and again."""
    height, width, _ = pixels.shape
    p = pixels.reshape(-1, 4)
    colors = p[:, :3].astype(np.float32)
    targets = cv2.resize(color_map.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC).reshape(-1, 3)
    targets = targets + np.random.default_rng(seed).normal(0, jitter, targets.shape).astype(np.float32) * colors.std(0)
    out = np.empty_like(p)
    sys.setrecursionlimit(10000)

    def split(positions, chosen):
        if len(positions) <= leaf:
            out[positions[np.lexsort(targets[positions].T[::-1])]] = p[chosen[np.lexsort(colors[chosen].T[::-1])]]
            return
        channel = np.argmax(np.ptp(targets[positions], 0) + np.ptp(colors[chosen], 0))
        half = len(positions) // 2
        positions = positions[np.argpartition(targets[positions, channel], half)]
        chosen = chosen[np.argpartition(colors[chosen, channel], half)]
        split(positions[:half], chosen[:half])
        split(positions[half:], chosen[half:])

    split(np.arange(len(p)), np.arange(len(p)))
    return np.ascontiguousarray(out.reshape(pixels.shape))


def run(*command):
    subprocess.run([str(c) for c in command], check=True, stdout=subprocess.DEVNULL)


def render(map_path, directory, width, sigma):
    height = width * 5 // 8
    directory.mkdir(parents=True, exist_ok=True)
    all_colors = directory / "all.npy"
    run(BUILD / "pixel-convert", "--all-colors", all_colors)
    colors = np.load(all_colors).reshape(-1, 4)
    all_colors.unlink()
    colors = colors[color_order(colors[:, :3])]
    pixels = np.ascontiguousarray(colors[np.linspace(0, len(colors) - 1, width * height).astype(int)])
    del colors
    np.random.default_rng(1).shuffle(pixels)
    start = directory / "start.npy"
    np.save(start, place(pixels.reshape(height, width, 4), np.load(map_path), 0.1, 1, max(width // 10, 8)))

    # The wallpaper's recipe: radii 256 then 192 at 2560 wide
    sorted_path = directory / "sorted.npy"
    for seed, (source, radius, per_pixel) in enumerate(((start, width // 10, 19670), (sorted_path, width * 3 // 40, 59010)), 1):
        run(BUILD / "pixel-sorter-cuda", source, sorted_path, "-k", radius, "--cuda-passes", 3, "--cuda-mirror-borders",
            "--seed", seed, "-s", 100000, "--max-attempted-swaps", per_pixel * width * height)
    run(BUILD / "pixel-convert", sorted_path, directory / "sorted.png")
    dither_prototype.run(str(directory / "sorted.png"), str(directory / "final.png"), sigma=sigma)

    final = directory / "final.npy"
    run(BUILD / "pixel-convert", directory / "final.png", final)
    run(BUILD / "judge", "--kernel-radius", 8, "--reference", start, final)
    final.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("combine")
    for name in ("base", "other", "out"):
        c.add_argument(name, type=Path)
    c.add_argument("--region", type=float, nargs=4, required=True, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    c.add_argument("--softness", type=float, default=0.05)
    r = commands.add_parser("render")
    r.add_argument("map", type=Path)
    r.add_argument("directory", type=Path)
    r.add_argument("--width", type=int, default=2560)
    r.add_argument("--sigma", type=float, default=1.2)
    args = parser.parse_args()

    if args.command == "combine":
        np.save(args.out, combine(np.load(args.base), np.load(args.other), args.region, args.softness))
    else:
        render(args.map, args.directory, args.width, args.sigma)


if __name__ == "__main__":
    main()
