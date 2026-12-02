# Generates large input images for the sorter into input/

import argparse

import numpy as np
from PIL import Image


def palette(width, height):
    """Tiles input/palette.png until it covers width x height pixels."""
    tile = np.array(Image.open("input/palette.png").convert("RGB"))

    repeats_y = -(-height // tile.shape[0])
    repeats_x = -(-width // tile.shape[1])
    tiled = np.tile(tile, (repeats_y, repeats_x, 1))[:height, :width]

    Image.fromarray(tiled).save(f"input/{width}x{height}_palette.png")


def all_colors():
    """Contains every one of the 256**3 RGB colors exactly once, in a 4096x4096 image."""
    r = np.arange(256, dtype=np.uint8)
    g = np.arange(256, dtype=np.uint8)
    b = np.arange(256, dtype=np.uint8).reshape(16, 16)  # b == by * 16 + bx

    # Axes are (by, g, bx, r), which flatten to (row, column) = (by * 256 + g, bx * 256 + r)
    img = np.empty((16, 256, 16, 256, 3), dtype=np.uint8)
    img[..., 0] = r
    img[..., 1] = g[None, :, None, None]
    img[..., 2] = b[:, None, :, None]

    Image.fromarray(img.reshape(4096, 4096, 3)).save("input/all_colors.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    palette_parser = subparsers.add_parser(
        "palette", help="writes input/<width>x<height>_palette.png"
    )
    palette_parser.add_argument("width", type=int)
    palette_parser.add_argument("height", type=int)

    subparsers.add_parser("all-colors", help="writes input/all_colors.png")

    args = parser.parse_args()

    if args.command == "palette":
        palette(args.width, args.height)
    else:
        all_colors()


if __name__ == "__main__":
    main()
