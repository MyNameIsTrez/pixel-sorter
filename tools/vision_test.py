#!/usr/bin/env python3
"""Write the line visibility test page, which plays like an aim trainer: each round shows a plain
color with a few soft lines at random places, and the viewer clicks the ones they see. An adaptive
procedure finds, per condition, the strength at which a line is found. Strength is an Oklab distance
for the straight test lines, and a multiple of the real color change for lines taken from an image
(vision_lines.json: cross profiles of lines of the owner's 4096x4096 background, scaled to 1024).

--context IMAGE shows those lines in their real surroundings instead, traced by drawing: four tiles cut from IMAGE (the
4096x4096 result the lines come from), some with the line, some with it removed by interpolating
across it. Strength 1 is the image as it is."""

import argparse
import base64
import json
import pathlib

import cv2
import numpy as np

# name: (Oklab background, direction of change). Chroma scaled by 0.85 to leave headroom.
STRAIGHT = {
    "green saturation": ([0.674, -0.149, 0.117], "saturation"),
    "green hue": ([0.674, -0.149, 0.117], "hue"),
    "green lightness": ([0.674, -0.149, 0.117], "lightness"),
    "red saturation": ([0.621, 0.186, 0.102], "saturation"),
    "orange saturation": ([0.859, -0.007, 0.146], "saturation"),
}

JS = r"""
// ---- model ----
const W = 1200, H = 700, SCALE = 2, U = 32, ROUNDS_PER_CONDITION = 3, LAPSE = 0.03, LUCK = 0.01;
const CONDS = [
  ...Object.entries(LINES).map(([name, l]) => ({name, image: true, ...l})),
  ...Object.entries(STRAIGHT).map(([name, [bg, dir]]) => ({name, image: false, bg, dir})),
];
const grid = c => { const [lo, hi] = c.image ? [0.05, 4] : [0.001, 0.08];
  return Array.from({length: 60}, (_, i) => lo * Math.pow(hi / lo, i / 59)); };
const pFound = (d, t) => LUCK + (1 - LAPSE - LUCK) * (1 - Math.exp(-Math.pow(d / t, 2)));
const newState = () => ({post: Array(60).fill(1 / 60), n: 0});
const estimate = (c, s) => { const g = grid(c); return Math.exp(s.post.reduce((a, p, i) => a + p * Math.log(g[i]), 0)); };
function update(c, s, d, found) {
  const g = grid(c);
  s.post = s.post.map((p, i) => p * (found ? pFound(d, g[i]) : 1 - pFound(d, g[i])));
  const z = s.post.reduce((a, b) => a + b); s.post = s.post.map(p => p / z); s.n++;
}
// from just below to well above the current estimate, so some are easy and some are hard
const pickStrength = (c, s) => estimate(c, s) * Math.exp(Math.log(0.6) + Math.random() * Math.log(4));
function straightLine(c, d) {
  const [L, a, b] = c.bg, C = Math.hypot(a, b);
  let delta;
  if (c.dir === 'saturation') delta = [0, -a * d / C, -b * d / C];
  else if (c.dir === 'lightness') delta = [-d, 0, 0];
  else { const h = Math.atan2(b, a) + 2 * Math.asin(Math.min(1, d / (2 * C))); delta = [0, C * Math.cos(h) - a, C * Math.sin(h) - b]; }
  const th = Math.random() * Math.PI, half = 40;
  return {dev: Array.from({length: 2 * U + 1}, (_, i) => delta.map(v => v * Math.exp(-((i - U) ** 2) / (2 * 9 * 9)))),
          pts: [[-half * Math.cos(th), -half * Math.sin(th)], [half * Math.cos(th), half * Math.sin(th)]]};
}
function shapeOf(c, d) {
  const l = c.image ? {dev: c.dev.map(v => v.map(x => x * d)), pts: c.pts} : straightLine(c, d);
  return {dev: l.dev, pts: l.pts.map(p => [p[0] * SCALE, p[1] * SCALE])};
}
function nearest(pts, x, y) { // distance, side and position along the polyline
  let best = null, along = 0;
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i], dx = pts[i + 1][0] - a[0], dy = pts[i + 1][1] - a[1], len = Math.hypot(dx, dy);
    const t = Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / (len * len)));
    const d = Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy);
    if (!best || d < best.d) best = {d, side: Math.sign(dx * (y - a[1] - t * dy) - dy * (x - a[0] - t * dx)) || 1, along: along + t * len};
    along += len;
  }
  best.total = along;
  return best;
}
function place(n) {
  for (;;) {
    const c = [];
    for (let tries = 0; tries < 500 && c.length < n; tries++) {
      const p = [130 + Math.random() * (W - 260), 120 + Math.random() * (H - 240)];
      if (c.every(q => Math.hypot(p[0] - q[0], p[1] - q[1]) > 230)) c.push(p);
    }
    if (c.length === n) return c;
  }
}
function toSrgb([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3,
        s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3;
  return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
          -0.0041960863 * l - 0.7034186147 * m + 1.6996104830 * s]
    .map(v => { v = Math.min(1, Math.max(0, v)); return 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055); });
}
function render(bg, marks, data) { // dithered into RGBA, so faint changes do not band
  const flat = toSrgb(bg);
  for (let k = 0; k < data.length; k += 4) {
    for (let j = 0; j < 3; j++) data[k + j] = Math.floor(flat[j] + Math.random());
    data[k + 3] = 255;
  }
  for (const m of marks)
    for (let y = Math.max(0, Math.floor(m.at[1] - 200)); y < Math.min(H, m.at[1] + 200); y++)
      for (let x = Math.max(0, Math.floor(m.at[0] - 200)); x < Math.min(W, m.at[0] + 200); x++) {
        const r = nearest(m.pts, x - m.at[0], y - m.at[1]), u = r.side * r.d / SCALE;
        if (Math.abs(u) >= U) continue;
        const i = Math.floor(u + U), f = u + U - i, e = Math.min(1, r.along / 50, (r.total - r.along) / 50), w = e * e * (3 - 2 * e);
        const rgb = toSrgb(bg.map((v, j) => v + w * (m.dev[i][j] * (1 - f) + m.dev[Math.min(i + 1, 2 * U)][j] * f)));
        const k = 4 * (y * W + x);
        for (let j = 0; j < 3; j++) data[k + j] = Math.floor(rgb[j] + Math.random());
      }
}
// ---- page ----
const $ = id => document.getElementById(id), KEY = 'vision-marks-2';
let states, order, done, log, clicks, round = null;
const cv = $('c'), ctx = cv.getContext('2d'), img = ctx.createImageData(W, H);
function plan() {
  const o = [];
  for (let r = 0; r < ROUNDS_PER_CONDITION; r++) {
    const ids = CONDS.map((_, i) => i);
    for (let i = ids.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [ids[i], ids[j]] = [ids[j], ids[i]]; }
    o.push(...ids);
  }
  return o;
}
function next() {
  if (done >= order.length) return finish();
  const i = order[done], c = CONDS[i], n = 2 + (Math.random() * 5 | 0); // 2 to 6, so the count is unknown
  const marks = place(n).map(at => { const d = pickStrength(c, states[i]); return {at, d, found: 0, ms: '', ...shapeOf(c, d)}; });
  render(c.bg, marks, img.data);
  ctx.putImageData(img, 0, 0);
  round = {i, marks, wrong: 0, shown: performance.now()};
  $('count').textContent = `round ${done + 1} of ${order.length}`;
}
function stroke(pts, at) {
  ctx.strokeStyle = '#000'; ctx.lineWidth = 2; ctx.beginPath();
  pts.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](at[0] + p[0], at[1] + p[1]));
  ctx.stroke();
}
function click(x, y) {
  if (!round) return;
  clicks.push([done + 1, Math.round(x), Math.round(y), Math.round(performance.now() - round.shown)].join(','));
  const hit = round.marks.find(m => nearest(m.pts, x - m.at[0], y - m.at[1]).d < 45);
  if (hit && !hit.found) { hit.found = 1; hit.ms = Math.round(performance.now() - round.shown); stroke(hit.pts, hit.at); }
  else if (!hit) { round.wrong++; ctx.strokeStyle = '#000'; ctx.lineWidth = 2; ctx.beginPath();
    ctx.moveTo(x - 7, y - 7); ctx.lineTo(x + 7, y + 7); ctx.moveTo(x + 7, y - 7); ctx.lineTo(x - 7, y + 7); ctx.stroke(); }
}
function end() {
  if (!round) return;
  const {i, marks, wrong, shown} = round, c = CONDS[i], secs = ((performance.now() - shown) / 1000).toFixed(1);
  for (const m of marks) {
    log.push([done + 1, c.name, m.d.toFixed(4), m.found, m.ms, wrong, secs, m.at.map(Math.round).join(' '),
              new Date().toISOString(), devicePixelRatio].join(','));
    update(c, states[i], m.d, !!m.found);
  }
  done++;
  localStorage.setItem(KEY, JSON.stringify({states, order, done, log, clicks}));
  next();
}
function report() {
  return 'condition,threshold,unit,lines\n' + CONDS.map((c, i) =>
      `${c.name},${c.image ? estimate(c, states[i]).toFixed(2) : (1000 * estimate(c, states[i])).toFixed(1)},` +
      `${c.image ? 'x the real line' : 'Oklab x1000'},${states[i].n}`).join('\n') +
    '\n\nround,condition,strength,found,ms,wrong_in_round,round_seconds,centre,time,pixel_ratio\n' + log.join('\n') +
    '\n\nround,click_x,click_y,ms\n' + clicks.join('\n') + '\n';
}
function finish() {
  round = null; $('play').hidden = true; $('end').hidden = false;
  $('save').href = URL.createObjectURL(new Blob([report()], {type: 'text/plain'}));
  $('save').download = 'vision_' + new Date().toISOString().replace(/[:.]/g, '-') + '.txt';
}
function start(resume) {
  const saved = resume && JSON.parse(localStorage.getItem(KEY) || 'null');
  if (saved) ({states, order, done, log, clicks} = saved);
  else { states = CONDS.map(newState); order = plan(); done = 0; log = []; clicks = []; }
  $('intro').hidden = true; $('end').hidden = true; $('play').hidden = false; next();
}
cv.onclick = e => { const r = cv.getBoundingClientRect(); click((e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height); };
$('go').onclick = end; $('stop').onclick = finish;
$('start').onclick = () => start(false); $('resume').onclick = () => start(true);
if (!localStorage.getItem(KEY)) $('resume').hidden = true;
"""

HTML = """<!doctype html><meta charset="utf-8"><title>find the lines</title>
<style>body{margin:0;background:#202020;color:#ddd;font:16px sans-serif;text-align:center}
canvas{width:1200px;max-width:100%;height:auto;cursor:crosshair}button{font-size:18px;margin:6px;padding:8px 18px}a{color:#8cf;font-size:20px}
[hidden]{display:none!important}</style>
<div id="intro"><h2>Find the lines</h2>
<p>Each round has a few soft lines. Click every one you see, then press "Next".<br>
Some are meant to be nearly invisible. About 4 minutes.</p>
<p><b>Set your usual brightness first.</b> Look as you normally do.</p>
<button id="start">Start</button><button id="resume">Resume</button></div>
<div id="play" hidden><canvas id="c" width="1200" height="700"></canvas><br>
<button id="go">Next</button> <span id="count"></span> <button id="stop">Stop</button></div>
<div id="end" hidden><h2>Done</h2><a id="save">Save results as file</a></div>
<script>"""


# approximate course of each ridge in the image scaled to 1024x1024, long enough to leave the tile, and
# the middle of the part the tile is cut around. Line 1 is one ridge with two parts.
LINE_1 = [(401, 512), (467, 458), (551, 429), (634, 404), (717, 375), (801, 342), (876, 290), (940, 245)]
STROKES = {
    "image line 1 unseen part": (LINE_1, (592, 417)),
    "image line 1 seen part": (LINE_1, (838, 316)),
    "image line 2": ([(890, 622), (938, 668), (966, 694), (992, 706), (1022, 713), (1060, 720)], (966, 694)),
}
HALF_WIDTH, CROP = 32, 232


def oklab(bgr):
    rgb = bgr[..., ::-1] / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(lin @ np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                                  [0.2119034982, 0.6806995451, 0.1073969566],
                                  [0.0883024619, 0.2817188376, 0.6299787005]]).T)
    return lms @ np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                           [1.9779984951, -2.4285922050, 0.4505937099],
                           [0.0259040371, 0.7827717662, -0.8086757660]]).T


def cut_lines(path):
    """For each line, a crop split into the surroundings without it and the line itself."""
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"cannot read {path}")
    lab = oklab(cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_AREA)).astype(np.float32)
    smooth = cv2.GaussianBlur(lab, (0, 0), 3)

    def at(img, points):
        p = points.reshape(-1, 1, 2).astype(np.float32)
        out = [cv2.remap(img, c[..., 0], c[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
               for c in np.array_split(p, len(p) // 30000 + 1)]  # remap takes under 32768 rows
        return np.concatenate(out).reshape(*points.shape[:-1], 3)

    result = {}
    for name, (course, middle) in STROKES.items():
        # the courses are approximate: follow the strongest bend within 20 px, smoothed along the ridge
        samples, normals, shifts = [], [], []
        for a, b in zip(np.array(course[:-1], float), np.array(course[1:], float)):
            t = (b - a) / np.linalg.norm(b - a)
            n = np.array([-t[1], t[0]])
            for along in np.arange(0, np.linalg.norm(b - a), 6):
                q = a + t * along + np.arange(-20, 21)[:, None] * n
                bend = at(smooth, q) - (at(smooth, q - 16 * n) + at(smooth, q + 16 * n)) / 2
                samples.append(a + t * along)
                normals.append(n)
                shifts.append(np.argmax(np.linalg.norm(bend, axis=1)) - 20)
        shifts = np.array([np.median(shifts[max(0, i - 6):i + 7]) for i in range(len(shifts))])
        shifts = np.array([np.mean(shifts[max(0, i - 3):i + 4]) for i in range(len(shifts))])
        pts = np.array(samples) + shifts[:, None] * np.array(normals)
        # smooth away kinks, which would leave slivers where the line is removed
        pad = 10
        ends = [pts[0] + (pts[0] - pts[5]) / 5 * np.arange(pad, 0, -1)[:, None],
                pts[-1] + (pts[-1] - pts[-6]) / 5 * np.arange(1, pad + 1)[:, None]]
        wide = np.concatenate([ends[0], pts, ends[1]])
        kernel = np.exp(-np.arange(-pad, pad + 1) ** 2 / (2 * 5.0**2))
        pts = np.stack([np.convolve(wide[:, i], kernel / kernel.sum(), "valid") for i in range(2)], -1)
        x0, y0 = (int(np.clip(round(c - CROP / 2), 0, 1024 - CROP)) for c in middle)
        yy, xx = np.mgrid[y0:y0 + CROP, x0:x0 + CROP].astype(float)
        pos = np.stack([xx, yy], -1)
        best = np.full(xx.shape, np.inf)
        signed, along, normal = np.zeros(xx.shape), np.zeros(xx.shape), np.zeros(pos.shape)
        done = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            length = np.linalg.norm(b - a)
            t = (b - a) / length
            n = np.array([-t[1], t[0]])
            pr = np.clip((pos - a) @ t, 0, length)
            d = np.linalg.norm(pos - a - pr[..., None] * t, axis=-1)
            near = d < best
            best = np.where(near, d, best)
            signed = np.where(near, (pos - a) @ n, signed)
            along = np.where(near, done + pr, along)
            normal[near] = n
            done += length
        crop = lab[y0:y0 + CROP, x0:x0 + CROP]
        left = at(smooth, pos - (signed + HALF_WIDTH)[..., None] * normal)
        right = at(smooth, pos + (HALF_WIDTH - signed)[..., None] * normal)
        across = left + (right - left) * ((signed + HALF_WIDTH) / (2 * HALF_WIDTH))[..., None]
        end = np.clip(np.minimum(along, done - along) / 25, 0, 1)
        weight = end * end * (3 - 2 * end) * np.clip((HALF_WIDTH - best) / 12, 0, 1)
        line = (smooth[y0:y0 + CROP, x0:x0 + CROP] - across) * weight[..., None]
        line = cv2.GaussianBlur(line.astype(np.float32), (0, 0), 3)

        # hits are judged along the strongest part of what was removed, which can lie beside the traced course
        tangent = np.gradient(pts, axis=0)
        across_pts = np.stack([-tangent[:, 1], tangent[:, 0]], -1) / np.linalg.norm(tangent, axis=1)[:, None]
        offsets = np.arange(-HALF_WIDTH, HALF_WIDTH + 1)
        q = pts[:, None] - [x0, y0] + offsets[:, None] * across_pts[:, None]
        peak = offsets[np.argmax(np.linalg.norm(at(line, q), axis=-1), axis=1)]
        peak = np.array([np.median(peak[max(0, i - 6):i + 7]) for i in range(len(peak))])
        peak = np.array([np.mean(peak[max(0, i - 3):i + 4]) for i in range(len(peak))])
        hits = pts + peak[:, None] * across_pts
        print(f"{name}: hit course {np.median(peak):+.0f} px from the traced one")

        def pack(a):
            return base64.b64encode(np.round(a * 20000).astype("<i2").tobytes()).decode()

        result[name] = {"base": pack(crop - line), "line": pack(line),
                        "pts": np.round(hits[::2] - [x0, y0], 1).tolist()}
    return result


JS_CONTEXT = r"""
const REACH = 40, MIN_NEAR = 80, T = 380, GAP = 14, COLS = 2, ROWS = 2, W = COLS * T + (COLS - 1) * GAP, H = ROWS * T + GAP, S = 2, VIEW = T / S;
const ROUNDS_PER_CONDITION = 5, LAPSE = 0.03, LUCK = 0.05;
const unpack = s => new Int16Array(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer);
const CONDS = Object.entries(LINES).map(([name, l]) => ({name, base: unpack(l.base), line: unpack(l.line), pts: l.pts}));
const GRID = Array.from({length: 60}, (_, i) => 0.05 * Math.pow(6 / 0.05, i / 59)); // x the real line
const pFound = (d, t) => LUCK + (1 - LAPSE - LUCK) * (1 - Math.exp(-Math.pow(d / t, 2)));
const newState = () => ({post: GRID.map(() => 1 / GRID.length), n: 0});
const estimate = s => Math.exp(s.post.reduce((a, p, i) => a + p * Math.log(GRID[i]), 0));
function update(s, d, found) {
  s.post = s.post.map((p, i) => p * (found ? pFound(d, GRID[i]) : 1 - pFound(d, GRID[i])));
  const z = s.post.reduce((a, b) => a + b); s.post = s.post.map(p => p / z); s.n++;
}
function toSrgb(L, a, b) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3,
        s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3;
  return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
          -0.0041960863 * l - 0.7034186147 * m + 1.6996104830 * s]
    .map(v => { v = Math.min(1, Math.max(0, v)); return 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055); });
}
// a tile shows a random window of the crop, randomly mirrored and turned by quarter turns
function newTile(slot, strength) {
  const room = CROP - VIEW, ox = Math.random() * room, oy = Math.random() * room, turn = Math.random() * 8 | 0;
  return {x: (slot % COLS) * (T + GAP), y: (slot / COLS | 0) * (T + GAP), ox, oy, turn, d: strength, found: 0, ms: ''};
}
function flip(tile, u, v) { // tile pixel <-> unturned tile pixel (each of the three steps undoes itself)
  if (tile.turn & 1) u = T - u;
  if (tile.turn & 2) v = T - v;
  return tile.turn & 4 ? [v, u] : [u, v];
}
function toCrop(tile, u, v) { const [a, b] = flip(tile, u, v); return [tile.ox + a / S, tile.oy + b / S]; }
function toTile(tile, p) {
  let u = (p[0] - tile.ox) * S, v = (p[1] - tile.oy) * S;
  if (tile.turn & 4) [u, v] = [v, u];
  return [tile.x + (tile.turn & 1 ? T - u : u), tile.y + (tile.turn & 2 ? T - v : v)];
}
function renderTile(cond, tile, data) {
  const px = [0, 0, 0];
  for (let v = 0; v < T; v++) for (let u = 0; u < T; u++) {
    let [cx, cy] = toCrop(tile, u + 0.5, v + 0.5);
    cx = Math.max(0, Math.min(CROP - 1.001, cx - 0.5)); cy = Math.max(0, Math.min(CROP - 1.001, cy - 0.5));
    const i = cx | 0, j = cy | 0, fx = cx - i, fy = cy - j, k = 3 * (j * CROP + i);
    for (let c = 0; c < 3; c++) {
      const get = a => (a[k + c] * (1 - fx) + a[k + c + 3] * fx) * (1 - fy) + (a[k + c + 3 * CROP] * (1 - fx) + a[k + c + 3 * CROP + 3] * fx) * fy;
      px[c] = (get(cond.base) + tile.d * get(cond.line)) / 20000;
    }
    const rgb = toSrgb(...px), o = 4 * ((tile.y + v) * W + tile.x + u);
    for (let c = 0; c < 3; c++) data[o + c] = Math.floor(rgb[c] + Math.random());
    data[o + 3] = 255;
  }
}
const $ = id => document.getElementById(id), KEY = 'vision-draw-1';
let states, order, done, log, strokes, round = null, pen = null;
const cv = $('c'), ctx = cv.getContext('2d'), img = ctx.createImageData(W, H);
function plan() {
  const o = [];
  for (let r = 0; r < ROUNDS_PER_CONDITION; r++) {
    const ids = CONDS.map((_, i) => i);
    for (let i = ids.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [ids[i], ids[j]] = [ids[j], ids[i]]; }
    o.push(...ids);
  }
  return o;
}
function next() {
  if (done >= order.length) return finish();
  const i = order[done], c = CONDS[i], n = 1 + (Math.random() * 3 | 0); // 1 to 3 of the 4 tiles have the ridge
  const slots = [0, 1, 2, 3].sort(() => Math.random() - 0.5);
  const tiles = slots.map((slot, k) => newTile(slot, k < n ? estimate(states[i]) * Math.exp(Math.log(0.6) + Math.random() * Math.log(4)) : 0));
  img.data.fill(0);
  for (const t of tiles) renderTile(c, t, img.data);
  ctx.putImageData(img, 0, 0);
  round = {i, tiles, drawn: [], shown: performance.now()};
  pen = null;
  $('count').textContent = `round ${done + 1} of ${order.length}`;
}
function distance(pts, x, y) {
  let best = Infinity;
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i], dx = pts[i + 1][0] - a[0], dy = pts[i + 1][1] - a[1];
    const t = Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy)));
    best = Math.min(best, Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy));
  }
  return best;
}
// points every 4 px along a drawn path, so that scoring does not depend on the mouse speed
function resample(path) {
  const out = [path[0]];
  let left = 4;
  for (let i = 1; i < path.length; i++) {
    let [x, y] = path[i - 1], len = Math.hypot(path[i][0] - x, path[i][1] - y);
    const dx = (path[i][0] - x) / (len || 1), dy = (path[i][1] - y) / (len || 1);
    while (len >= left) { x += dx * left; y += dy * left; len -= left; left = 4; out.push([x, y]); }
    left -= len;
  }
  return out;
}
// a stroke follows the ridge when at least half of it, and at least MIN_NEAR px, lies within REACH of it
function follows(pts, path) {
  const points = resample(path), near = points.filter(p => distance(pts, p[0], p[1]) < REACH).length;
  return near >= points.length / 2 && 4 * near >= MIN_NEAR;
}
function show() { // the tiles with the strokes drawn so far, all alike: no feedback
  ctx.putImageData(img, 0, 0);
  ctx.strokeStyle = '#000'; ctx.lineWidth = 2;
  for (const s of pen ? [...round.drawn, pen] : round.drawn) {
    ctx.beginPath();
    s.path.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](p[0], p[1]));
    ctx.stroke();
  }
}
function press(x, y) {
  if (!round) return;
  const tile = round.tiles.findIndex(t => x >= t.x && x < t.x + T && y >= t.y && y < t.y + T);
  if (tile >= 0) pen = {tile, path: [[x, y]], from: Math.round(performance.now() - round.shown)};
}
function move(x, y) { // a stroke stays in the tile it started in
  if (!pen) return;
  const t = round.tiles[pen.tile];
  pen.path.push([Math.max(t.x, Math.min(t.x + T - 1, x)), Math.max(t.y, Math.min(t.y + T - 1, y))]);
  show();
}
function release() {
  if (!pen) return;
  pen.to = Math.round(performance.now() - round.shown);
  if (resample(pen.path).length > 2) round.drawn.push(pen); // a stray click is not a stroke
  pen = null;
  show();
}
function undo() { if (round) { round.drawn.pop(); show(); } }
function end() {
  if (!round) return;
  const {i, tiles, drawn, shown} = round, secs = ((performance.now() - shown) / 1000).toFixed(1);
  tiles.forEach((t, k) => {
    const pts = CONDS[i].pts.map(p => toTile(t, p)), mine = drawn.filter(s => s.tile === k);
    const found = mine.some(s => follows(pts, s.path)); // also scored where the ridge was removed, as a control
    log.push([done + 1, CONDS[i].name, k, t.d.toFixed(4), +found, mine.length, t.x, t.y, t.ox.toFixed(1), t.oy.toFixed(1), t.turn, secs,
              new Date().toISOString(), devicePixelRatio].join(','));
    if (t.d > 0) update(states[i], t.d, found);
  });
  for (const s of drawn)
    strokes.push([done + 1, s.tile, s.from, s.to, resample(s.path).map(p => p.map(Math.round).join(' ')).join(';')].join(','));
  done++;
  localStorage.setItem(KEY, JSON.stringify({states, order, done, log, strokes}));
  next();
}
function report() {
  return 'condition,threshold_x_real_line,lines\n' + CONDS.map((c, i) => `${c.name},${estimate(states[i]).toFixed(2)},${states[i].n}`).join('\n') +
    '\n\nround,condition,tile,strength,found,strokes,tile_x,tile_y,window_x,window_y,turn,round_seconds,time,pixel_ratio\n' + log.join('\n') +
    '\n\nround,tile,from_ms,to_ms,points\n' + strokes.join('\n') + '\n';
}
function finish() {
  round = null; $('play').hidden = true; $('end').hidden = false;
  $('save').href = URL.createObjectURL(new Blob([report()], {type: 'text/plain'}));
  $('save').download = 'vision_draw_' + new Date().toISOString().replace(/[:.]/g, '-') + '.txt';
}
function start(resume) {
  const saved = resume && JSON.parse(localStorage.getItem(KEY) || 'null');
  if (saved) ({states, order, done, log, strokes} = saved);
  else { states = CONDS.map(newState); order = plan(); done = 0; log = []; strokes = []; }
  $('intro').hidden = true; $('end').hidden = true; $('play').hidden = false; next();
}
const where = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height]; };
cv.onpointerdown = e => { if (e.button === 0) { cv.setPointerCapture(e.pointerId); press(...where(e)); } };
cv.onpointermove = e => move(...where(e));
cv.onpointerup = cv.onpointercancel = release;
$('undo').onclick = undo;
$('go').onclick = end; $('stop').onclick = finish;
$('start').onclick = () => start(false); $('resume').onclick = () => start(true);
if (!localStorage.getItem(KEY)) $('resume').hidden = true;
"""


def context_page(image):
    html = HTML
    for old, new in (
        ('Each round has a few soft lines. Click every one you see, then press "Next".<br>\nSome are meant to be nearly invisible. About 4 minutes.',
         'Each round shows four squares cut from your background. Hold the left button and trace every line, '
         'crease or edge you can see, also around round regions, one stroke each. Rough is fine, and nothing is '
         'wrong. Leave a smooth square empty, then press "Next". About 5 minutes.'),
        ('<canvas id="c" width="1200" height="700">', '<canvas id="c" width="774" height="774" style="touch-action:none">'),
        ("width:1200px", "width:774px"),
        ('<button id="go">Next</button>', '<button id="undo">Undo</button> <button id="go">Next</button>'),
    ):
        assert old in html, old
        html = html.replace(old, new)
    data = f"const CROP = {CROP};\nconst LINES = {json.dumps(cut_lines(image))};\n"
    return html + data + JS_CONTEXT + "</script>\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="HTML file to write")
    parser.add_argument("--context", metavar="IMAGE", help="test the image lines in their real surroundings")
    args = parser.parse_args()
    if args.context:
        pathlib.Path(args.output).write_text(context_page(args.context))
        return
    lines = (pathlib.Path(__file__).parent / "vision_lines.json").read_text()
    data = f"const LINES = {lines};\nconst STRAIGHT = {json.dumps(STRAIGHT)};\n"
    pathlib.Path(args.output).write_text(HTML + data + JS + "</script>\n")


if __name__ == "__main__":
    main()
