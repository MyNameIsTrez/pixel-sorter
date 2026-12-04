#!/usr/bin/env python3
"""Click game: which of two made up color transitions is harsher? What turns a gradient into a line?

usage: transition_test.py page.html pairs.json

Each square holds one straight transition: a ramp (flat, change, flat) or a streak (there and back) of some color
change, width and bend softness. pairs.json records the shapes and what candidate measures say.
"""
import base64
import json
import sys

import cv2
import numpy as np

import compare_test

SIZE, PAIRS, REPEATS = 380, 64, 8
CHANGE, WIDTH, SOFT = (6, 12, 24), (8, 32, 128), (2, 8, 24)  # CIELAB units, px, Gaussian sigma in px
# CIELAB base color and unit direction of the change: mostly more saturation, as along the traced streaks
COLORS = (((60, -40, 35), (0, -0.75, 0.66)), ((45, 22, -45), (0, 0.44, -0.9)), ((55, 45, -15), (0, 0.95, -0.32)),
          ((30, 3, 3), (1, 0, 0)))


def smooth(f, sigma):
    return cv2.GaussianBlur(f.reshape(1, -1), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE).ravel()


def profile(shape, change, width, soft):
    x = np.arange(-400, 401, dtype=np.float64)
    if shape == "ramp":
        f = np.clip(x / width + 0.5, 0, 1)
    else:
        f = np.clip(1 - np.abs(x) / width, 0, 1)
    return x, change * smooth(f, soft)


def measures(f):
    out = {"slope": float(np.abs(np.diff(f)).max())}
    for s in (2, 4, 16):
        out[f"bend{s}"] = float(np.abs(np.diff(smooth(f, s), 2)).max())
    return out


def square(stim, color, offset, rng):
    x, f = profile(*stim)
    row = np.interp(np.arange(SIZE) - SIZE / 2 - offset, x, f - f.max() / 2)
    base, direction = COLORS[color]
    lab = (np.array(base) + row[:, None] * np.array(direction)).astype(np.float32)
    bgr = cv2.cvtColor(np.repeat(lab[None], SIZE, 0), cv2.COLOR_Lab2BGR) * 255
    assert bgr.min() > 0.5 and bgr.max() < 254.5, ("out of gamut", color, stim)
    # triangular dither, so that 8 bit steps do not draw lines of their own
    bgr += rng.random(bgr.shape) - rng.random(bgr.shape)
    return base64.b64encode(cv2.imencode(".png", np.clip(np.rint(bgr), 0, 255).astype(np.uint8))[1]).decode()


def dominated(a, b):  # same shape and one is at least as strong in every way: the answer is not in doubt
    if a[0] != b[0]:
        return False
    d = np.array([a[1] - b[1], b[2] - a[2], b[3] - a[3]])
    return (d >= 0).all() or (d <= 0).all()


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    rng = np.random.default_rng(1)
    stims = [(s, c, w, b) for s in ("ramp", "streak") for c in CHANGE for w in WIDTH for b in SOFT]
    used = np.zeros(len(stims))
    pairs = []
    while len(pairs) < PAIRS:
        a, b = rng.choice(len(stims), 2, replace=False, p=np.exp(-used) / np.exp(-used).sum())
        if dominated(stims[a], stims[b]):
            continue
        used[[a, b]] += 1
        pairs.append((int(a), int(b), len(pairs) % len(COLORS), "new"))
    for k in rng.choice(PAIRS, REPEATS, replace=False):  # swapped repeats, to measure consistency
        a, b, color, _ = pairs[k]
        pairs.append((b, a, color, f"repeat_of_{k}"))
    pairs = [pairs[k] for k in rng.permutation(len(pairs))]
    squares, shown, record = [], [], []
    for a, b, color, kind in pairs:
        shown.append([len(squares), len(squares) + 1])
        for i in (a, b):
            squares.append(square(stims[i], color, int(rng.integers(-60, 61)), rng))
        record.append({"kind": kind, "color": color,
                       "sides": [dict(zip(("shape", "change", "width", "soft"), stims[i]), **measures(profile(*stims[i])[1]))
                                 for i in (a, b)]})
    html = compare_test.PAGE
    for old, new in (
        ("Click the square with the harsher edge, the one that bothers you more. If neither stands out more, pick\neither one.",
         "Click the square with the harder line or harsher gradient, the one that would bother you more. If neither\ndoes, pick either one."),
        ("Which edge is harsher?", "Which is harsher?"), ("'vision-compare-1'", "'vision-transition-1'"),
        ("'vision_compare_'", "'vision_transition_'"),
        # decode() on this many images left the page black in headless Chromium: wait for load events instead
        ("Promise.all(images.map(i => i.decode())).then(draw);",
         "Promise.all(images.map(i => i.complete || new Promise(r => i.onload = r))).then(draw);")):
        assert old in html, old
        html = html.replace(old, new)
    with open(sys.argv[1], "w") as f:
        f.write(html.replace("<script>\n", f"<script>\nconst SQUARES = {json.dumps(squares)}, PAIRS = {json.dumps(shown)};\n", 1))
    with open(sys.argv[2], "w") as f:
        json.dump(record, f)
    new = [r for r in record if r["kind"] == "new"]
    for m in ("bend2", "bend4", "bend16"):
        print(m, "disagrees with slope on", sum((r["sides"][0][m] > r["sides"][1][m]) != (r["sides"][0]["slope"] > r["sides"][1]["slope"]) for r in new), "pairs")


if __name__ == "__main__":
    main()
