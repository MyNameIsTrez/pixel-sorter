#!/usr/bin/env python3
"""Writes a page where the owner clicks which of two squares has the harsher edge.

usage: compare_test.py [--draw] page.html pairs.json image.png [image.png ...]

--draw asks him to trace the most obnoxious edge of the two squares instead, and uses new pairs.

The squares are cut from the images (shown as in vision_test.py --context). pairs.json records what each edge
measure predicts, so it can be committed before the answers.
"""
import base64
import json
import sys

import cv2
import numpy as np

VIEW, SEED = 190, 1
MARGIN = 80  # keeps out the borders, where clipped neighborhoods leave lines that mirrored borders have solved
SRGB_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                     [0.0883024619, 0.2817188376, 0.6299787005]])
LMS_OKLAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                      [0.0259040371, 0.7827717662, -0.8086757660]])


def spaces(bgr):
    srgb = bgr[..., ::-1] / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    oklab = np.cbrt(lin @ SRGB_LMS.T) @ LMS_OKLAB.T
    xyz = lin @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    f = xyz / [0.9505, 1, 1.089]
    f = np.where(f > 0.008856, np.cbrt(f), 7.787 * f + 16 / 116)
    cielab = np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
    bt2020 = lin @ np.array([[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]]).T
    lms = bt2020 @ (np.array([[1688, 2146, 262], [683, 2951, 462], [99, 309, 3688]]) / 4096).T
    y = (np.clip(lms, 0, 1) * 120 / 10000) ** (2610 / 16384)
    pq = ((3424 / 4096 + 2413 / 128 * y) / (1 + 2392 / 128 * y)) ** (2523 / 32)
    ictcp = pq @ (np.array([[2048, 2048, 0], [6610, -13613, 7003], [17933, -17390, -543]]) / 4096).T
    # the measures fitted to the traced strokes (RESEARCH.md), as channel weights
    return {"ictcp": ictcp, "oklab": oklab, "oklab_chroma": oklab * [0, 0.5, 2], "cielab": cielab * [0, 1, 2],
            "srgb": srgb * [1, 2, 2]}


def slope(img):
    smooth = cv2.GaussianBlur(img, (0, 0), 3)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt((gx**2 + gy**2).sum(-1))


def choose_pairs(scores, windows, rng, plan):
    names = list(next(iter(scores)).keys())
    ranks = {n: np.argsort(np.argsort([s[n] for s in scores])) / (len(scores) - 1) for n in names}
    used = []

    def free(i):
        return all(windows[i][0] != windows[j][0] or max(abs(windows[i][1] - windows[j][1]),
                   abs(windows[i][2] - windows[j][2])) >= VIEW // 2 for j in used)

    pairs = []

    def take(count, kind, value):
        order = rng.permutation(len(windows))
        for _ in range(count):
            a = next(i for i in order if free(i))
            used.append(a)
            rest = [j for j in order if free(j)]
            b = max(rest, key=lambda j: value(a, j)) if value else rest[0]
            used.append(b)
            pairs.append((int(a), int(b), kind))

    # pairs where two measures disagree the most about which square is harsher
    for other, count in plan[0]:
        first = ranks["ictcp"]
        take(count, f"ictcp_vs_{other}", lambda a, b: min((first[a] - first[b]) * (ranks[other][b] - ranks[other][a]), 1)
             if (first[a] - first[b]) * (ranks[other][b] - ranks[other][a]) > 0 else -1)
    take(plan[1], "random", None)
    for k in rng.choice(len(pairs), plan[2], replace=False):  # repeats, swapped, to measure his consistency
        a, b, _ = pairs[k]
        pairs.append((b, a, f"repeat_of_{k}"))
    return [pairs[k] for k in rng.permutation(len(pairs))], pairs


PAGE = """<!doctype html><meta charset="utf-8"><title>Which edge is harsher?</title>
<body style="background:#000;color:#ccc;font:16px sans-serif;text-align:center;user-select:none">
<p>Click the square with the harsher edge, the one that bothers you more. If neither stands out more, pick
either one. Go with your first impression.</p>
<p id="count"></p><canvas id="c" width="800" height="380"></canvas>
<p><button id="undo">Undo</button> <button id="save">Save results as file</button></p>
<script>
const KEY = 'vision-compare-1', $ = i => document.getElementById(i), ctx = $('c').getContext('2d');
const answers = JSON.parse(localStorage.getItem(KEY) || '[]');
const images = SQUARES.map(s => { const i = new Image(); i.src = 'data:image/png;base64,' + s; return i; });
let turns, shown;
function draw() {
  ctx.clearRect(0, 0, 800, 380);
  const k = answers.length;
  $('count').textContent = k < PAIRS.length ? `${k + 1} of ${PAIRS.length}` : 'Done. Click "Save results as file".';
  if (k >= PAIRS.length) return;
  turns = [0, 1].map(() => Math.random() * 8 | 0);
  PAIRS[k].forEach((id, side) => {
    const t = turns[side];
    ctx.save();
    ctx.translate(side * 420 + 190, 190);
    ctx.rotate((t & 3) * Math.PI / 2);
    ctx.scale(t & 4 ? -1 : 1, 1);
    ctx.drawImage(images[id], -190, -190, 380, 380);
    ctx.restore();
  });
  shown = performance.now();
}
function answer(choice, path = '') {
  if (answers.length >= PAIRS.length || performance.now() - shown < 250) return; // no accidental double clicks
  answers.push([answers.length, choice, Math.round(performance.now() - shown), ...turns, devicePixelRatio, new Date().toISOString(), path]);
  localStorage.setItem(KEY, JSON.stringify(answers));
  draw();
}
$('c').onclick = e => {
  const r = $('c').getBoundingClientRect(), x = (e.clientX - r.left) * 800 / r.width;
  if (x < 380) answer('left'); else if (x >= 420) answer('right');
};
$('undo').onclick = () => { answers.pop(); localStorage.setItem(KEY, JSON.stringify(answers)); draw(); };
$('save').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['pair,choice,ms,turn_left,turn_right,pixel_ratio,time,path\\n' + answers.join('\\n') + '\\n']));
  a.download = 'vision_compare_' + new Date().toISOString().replace(/[:.]/g, '-') + '.txt';
  a.click();
};
Promise.all(images.map(i => i.decode())).then(draw);
</script>
"""


# tracing instead of clicking: the stroke's square is the harsher one. Points are canvas px within that square as shown.
DRAW = """<script>
const cv = $('c');
let pen = null;
cv.onclick = null;
cv.style.touchAction = 'none';
const where = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * 800 / r.width, (e.clientY - r.top) * 380 / r.height]; };
function release() {
  if (!pen) return;
  const {side, points} = pen;
  pen = null;
  let length = 0;
  for (let i = 1; i < points.length; i++) length += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  if (length >= 15) answer(side ? 'right' : 'left', points.map(p => Math.round(p[0] - 420 * side) + ' ' + Math.round(p[1])).join(';'));
}
cv.onpointerdown = e => {
  const [x, y] = where(e);
  if (e.button !== 0 || answers.length >= PAIRS.length || (x >= 380 && x < 420)) return;
  cv.setPointerCapture(e.pointerId);
  pen = {side: x < 380 ? 0 : 1, points: [[x, y]]};
};
cv.onpointermove = e => {
  if (!pen) return;
  const [x, y] = where(e), left = 420 * pen.side;
  if (x < left || x >= left + 380 || y < 0 || y >= 380) return release(); // leaving the square ends the stroke
  ctx.strokeStyle = '#000';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(...pen.points[pen.points.length - 1]);
  ctx.lineTo(x, y);
  ctx.stroke();
  pen.points.push([x, y]);
};
cv.onpointerup = cv.onpointercancel = release;
$('next').onclick = () => answer('none');
</script>
"""


def main():
    draw = "--draw" in sys.argv
    if draw:
        sys.argv.remove("--draw")
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    page, record, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    rng = np.random.default_rng(SEED + draw)
    # (measure set against ICtCp, pairs), random pairs, repeats
    plan = ((("oklab_chroma", 14), ("cielab", 14)), 10, 4) if draw else ((("oklab", 24), ("srgb", 8), ("oklab_chroma", 8)), 20, 8)
    images = []
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            raise SystemExit(f"cannot read {path}")
        images.append(cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_AREA))
    maps = [{n: slope(v) for n, v in spaces(im).items()} for im in images]
    windows = [(int(rng.integers(len(images))), *(int(v) for v in rng.integers(MARGIN, 1024 - VIEW - MARGIN, 2))) for _ in range(3000)]
    # a square's harshness is its strongest slope, away from the very border
    scores = [{n: float(np.percentile(m[y + 8:y + VIEW - 8, x + 8:x + VIEW - 8], 97)) for n, m in maps[i].items()}
              for i, x, y in windows]
    pairs, unshuffled = choose_pairs(scores, windows, rng, plan)
    ids = sorted({i for a, b, _ in pairs for i in (a, b)})
    squares = []
    for i in ids:
        k, x, y = windows[i]
        squares.append(base64.b64encode(cv2.imencode(".png", images[k][y:y + VIEW, x:x + VIEW])[1]).decode())
    shown = [[ids.index(a), ids.index(b)] for a, b, _ in pairs]
    html = PAGE
    if draw:
        for old, new in (
            ("Click the square with the harsher edge, the one that bothers you more. If neither stands out more, pick\neither one. Go with your first impression.",
             "Trace the edge that bothers you most, in whichever square it is (hold the left button). Releasing moves on.\n"
             "Only if you see no crease in either square, click \"Next\"."),
            ('<button id="undo">', '<button id="next">Next</button> <button id="undo">'),
            ("'vision-compare-1'", "'vision-obnoxious-3'"), ("'vision_compare_'", "'vision_obnoxious_'")):
            assert old in html, old
            html = html.replace(old, new)
        html += DRAW
    with open(page, "w") as f:
        f.write(html.replace("<script>\n", f"<script>\nconst SQUARES = {json.dumps(squares)}, PAIRS = {json.dumps(shown)};\n", 1))
    with open(record, "w") as f:
        json.dump({"images": paths, "view": VIEW,
                   "squares": [{"window": windows[i], "scores": scores[i]} for i in ids],
                   "pairs": [{"squares": s, "kind": kind} for s, (_, _, kind) in zip(shown, pairs)]}, f)
    names = scores[0].keys()
    harsher = {n: [scores[a][n] > scores[b][n] for a, b, k in pairs if not k.startswith("repeat")] for n in names}
    print(len(pairs), "pairs; share where each measure disagrees with ictcp:",
          {n: round(float(np.mean(np.array(v) != np.array(harsher["ictcp"]))), 2) for n, v in harsher.items()})


if __name__ == "__main__":
    main()
