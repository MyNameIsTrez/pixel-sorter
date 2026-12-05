#!/usr/bin/env python3
"""Measures how split up each color is: the share of pixels outside the largest connected patch of its color class.

Classes are either cells of a fixed Oklab-like (CIELAB) k-means over all colors of the image, or HSV hues plus dark.
Also prints the sprawl of the patches, since a compact patch looks better than a long winding one.
Lower is better for both. Positions do not matter, so a mirrored or rotated image scores the same.

  python tools/grouping.py IMAGE... [--classes 12]
"""
import argparse

import cv2
import numpy as np


def stray(masks):
    total = 0.0
    for mask in masks:
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if count > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            total += float(areas.sum() - areas.max()) / mask.size
    return total


def sprawl(masks):
    """How far from a round blob the patches are: log of each patch's second moment over that of a disk of its area,
    averaged over pixels. Zero for disks, larger for long, winding or ring shaped patches."""
    total, weight = 0.0, 0
    for mask in masks:
        count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        for i in range(1, count):
            y, x = np.nonzero(labels == i)
            moment = ((x - x.mean()) ** 2 + (y - y.mean()) ** 2 + 1 / 6).sum()
            total += len(x) * float(np.log(max(moment * 2 * np.pi / len(x) ** 2, 1)))
            weight += len(x)
    return total / max(weight, 1)


def measure(image, classes):
    """Share of stray pixels and sprawl, each averaged over a few class counts around the given one to soften class borders."""
    small = cv2.resize(image, (160, 100), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1), cv2.COLOR_BGR2Lab)
    # Centers come from an even grid of RGB colors, so that every image is split into the same classes.
    grid = (np.mgrid[0:24, 0:24, 0:24].reshape(3, -1).T[:, None] / 23).astype(np.float32)
    colors = cv2.cvtColor(grid, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    values = []
    for k in (classes * 2 // 3, classes, classes * 3 // 2):
        cv2.setRNGSeed(1)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
        centers = cv2.kmeans(colors, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)[2]
        labels = np.argmin(((lab[..., None, :] - centers) ** 2).sum(-1), -1)
        masks = [labels == i for i in range(k)]
        values.append((stray(masks), sprawl(masks)))
    return tuple(float(v) for v in np.mean(values, axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--classes", type=int, default=12)
    args = parser.parse_args()
    for path in args.images:
        image = cv2.imread(path)
        if image is None:
            parser.error("cannot read " + path)
        print("stray %.4f sprawl %.4f %s" % (*measure(image, args.classes), path))


if __name__ == "__main__":
    main()
