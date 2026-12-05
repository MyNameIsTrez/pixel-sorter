#!/usr/bin/env python3
"""Prints an image as a small grid of letters, one per square cell's average color, with chess-like coordinates.
Each letter is printed in that average color (24 bit ANSI), on a mid grey so that near black stays readable.

Columns are lettered from the left, rows numbered from the bottom, as on a chess board.

  python tools/ascii_map.py IMAGE [--columns 16]
"""
import argparse
import colorsys
import string

import cv2

# upper hue bound in degrees, letter
HUES = ((15, "R"), (45, "O"), (70, "Y"), (160, "G"), (200, "C"), (255, "B"), (285, "V"), (320, "M"), (345, "P"), (360, "R"))
LEGEND = """R red  O orange  Y yellow  G green  C cyan  B blue  V violet  M magenta  P pink
lowercase: a dark shade of it   K near black   W white or very pale   . greyish"""


def letter(red, green, blue):
    hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
    if value < 0.2:
        return "K"
    if saturation < 0.25:
        return "W" if value > 0.75 else "."
    name = next(n for bound, n in HUES if hue * 360 <= bound)
    return name if value >= 0.55 else name.lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--columns", type=int, default=16, choices=range(2, 27), metavar="2..26")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        parser.error("cannot read " + args.image)
    height, width = image.shape[:2]
    rows = round(args.columns * height / width)
    cells = cv2.resize(image, (args.columns, rows), interpolation=cv2.INTER_AREA) / 255
    names = "   " + " ".join(string.ascii_uppercase[: args.columns])
    print(names)
    for number, row in zip(range(rows, 0, -1), cells):
        colored = ""
        for blue, green, red in row:
            r, g, b = (round(255 * float(v)) for v in (red, green, blue))
            colored += "\033[48;2;128;128;128;38;2;%d;%d;%d;1m%s " % (r, g, b, letter(red, green, blue))
        print("%2d %s\033[0m %d" % (number, colored, number))
    print(names)
    print(LEGEND)


if __name__ == "__main__":
    main()
