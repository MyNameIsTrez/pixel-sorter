#!/usr/bin/env python3
"""Combines layout maps, and renders a wallpaper from one.

A map is a small square .npy of colors (96x96x3, the sorter's color encoding) saying roughly where each color should go.
It only decides the starting arrangement: every one of the evenly spread input colors is still used exactly once.

  python tools/layout.py combine BASE.npy OTHER.npy OUT.npy --region LEFT TOP RIGHT BOTTOM [--softness 0.05]
      takes OTHER inside the region (fractions of the image, from the top left) and BASE outside it
  python tools/layout.py board SORTED.png OUT.npy
      makes a map from a sorted picture. Rendering it gives nearly the same board again, so start moves from this: a
      hand made map's board can look very unlike what the sorter turns it into.
  python tools/layout.py move MAP.npy OUT.npy J10 K10 L10 [--softness 2]
      moves chess-like squares (the board of tools/ascii_map.py): each square's contents go to the next square named,
      the last one's to the first. Prints the planned board; the sorter's result needs a render and may differ.
  python tools/layout.py render MAP.npy OUT_DIR [--width 2560] [--sigma 1.2] [--effort 0.1]
      writes OUT_DIR/final.png at 16:10: places the colors, sorts, runs the grain pass and checks the pixels
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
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


def move(color_map, squares, softness, columns=16, rows=10):
    """Cycles the contents of board squares, with edges softened over softness map cells."""
    size = len(color_map)
    base = color_map.astype(np.float32)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    centers, masks = [], []
    for square in squares:
        column, row = ord(square[0].upper()) - ord("A"), rows - int(square[1:])
        if not (0 <= column < columns and 0 <= row < rows):
            raise SystemExit("no such square: " + square)
        cx, cy = (column + 0.5) * size / columns, (row + 0.5) * size / rows
        inside = (np.abs(x + 0.5 - cx) <= size / columns / 2) & (np.abs(y + 0.5 - cy) <= size / rows / 2)
        centers.append((cx, cy))
        masks.append(cv2.GaussianBlur(inside.astype(np.float32), (0, 0), softness, borderType=cv2.BORDER_REPLICATE))
    total = np.maximum(sum(masks), 1)
    result = base * (1 - sum(masks) / total)[..., None]
    for i, (mask, (cx, cy)) in enumerate(zip(masks, centers)):
        from_x, from_y = centers[i - 1]
        moved = cv2.remap(base, x + np.float32(from_x - cx), y + np.float32(from_y - cy), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
        result += moved * (mask / total)[..., None]
    return result


def board(image_path):
    """Shrinks a sorted picture to a 96x96 map."""
    with tempfile.TemporaryDirectory() as directory:
        converted = Path(directory) / "image.npy"
        run(BUILD / "pixel-convert", image_path, converted)
        pixels = np.load(converted)[..., :3].astype(np.float32)
    return cv2.resize(pixels, (96, 96), interpolation=cv2.INTER_AREA)


def show(color_map):
    """Prints the planned board of a map."""
    with tempfile.TemporaryDirectory() as directory:
        pixels = np.zeros((len(color_map), len(color_map), 4), np.uint16)
        pixels[..., :3] = np.clip(color_map.round(), 0, 65535)
        source, image = Path(directory) / "map.npy", Path(directory) / "map.png"
        np.save(source, pixels)
        run(BUILD / "pixel-convert", source, image)
        cv2.imwrite(str(image), cv2.resize(cv2.imread(str(image)), (1280, 800), interpolation=cv2.INTER_CUBIC))
        subprocess.run([sys.executable, str(Path(__file__).parent / "ascii_map.py"), str(image)], check=True)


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


def sorted_colors(directory):
    """All 16.7 million colors along a Hilbert curve. Ordering them takes about 15 s, so the result is kept in build/."""
    cache = BUILD / "colors_hilbert.npy"
    order_code = Path(__file__).with_name("multires.py")
    if cache.exists() and cache.stat().st_mtime > order_code.stat().st_mtime:
        return np.load(cache)
    all_colors = directory / "all.npy"
    run(BUILD / "pixel-convert", "--all-colors", all_colors)
    colors = np.load(all_colors).reshape(-1, 4)
    all_colors.unlink()
    colors = colors[color_order(colors[:, :3])]
    # Renamed into place, so that a stopped run leaves no partial cache
    partial = directory / "colors_hilbert.npy"
    np.save(partial, colors)
    shutil.move(partial, cache)
    return colors


def render(map_path, directory, width, sigma, effort=0.1):
    height = width * 5 // 8
    directory.mkdir(parents=True, exist_ok=True)
    colors = sorted_colors(directory)
    pixels = np.ascontiguousarray(colors[np.linspace(0, len(colors) - 1, width * height).astype(int)])
    del colors
    np.random.default_rng(1).shuffle(pixels)
    start = directory / "start.npy"
    np.save(start, place(pixels.reshape(height, width, 4), np.load(map_path), 0.1, 1, max(width // 10, 8)))

    # The wallpaper's recipe: radii 256 then 192 at 2560 wide
    sorted_path = directory / "sorted.npy"
    for seed, (source, radius, per_pixel) in enumerate(((start, width // 10, 19670), (sorted_path, width * 3 // 40, 59010)), 1):
        run(BUILD / "pixel-sorter-cuda", source, sorted_path, "-k", radius, "--cuda-passes", 3, "--cuda-mirror-borders",
            "--seed", seed, "-s", 100000, "--max-attempted-swaps", int(effort * per_pixel * width * height))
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
    b = commands.add_parser("board")
    b.add_argument("image", type=Path)
    b.add_argument("out", type=Path)
    m = commands.add_parser("move")
    m.add_argument("map", type=Path)
    m.add_argument("out", type=Path)
    m.add_argument("squares", nargs="+")
    m.add_argument("--softness", type=float, default=2)
    r = commands.add_parser("render")
    r.add_argument("map", type=Path)
    r.add_argument("directory", type=Path)
    r.add_argument("--width", type=int, default=2560)
    r.add_argument("--sigma", type=float, default=1.2)
    r.add_argument("--effort", type=float, default=0.1, help="scales the swaps tried per pixel; 1 is what backgrounds up to 2026-12-05 used")
    args = parser.parse_args()

    if args.command == "combine":
        np.save(args.out, combine(np.load(args.base), np.load(args.other), args.region, args.softness))
    elif args.command == "board":
        result = board(args.image)
        np.save(args.out, result)
        show(result)
    elif args.command == "move":
        result = move(np.load(args.map), args.squares, args.softness)
        np.save(args.out, result)
        show(result)
    else:
        render(args.map, args.directory, args.width, args.sigma, args.effort)


if __name__ == "__main__":
    main()
