#!/usr/bin/env python3
"""Write the line visibility test page, which plays like an aim trainer: each round shows a plain
color with a few soft lines at random places, and the viewer clicks the ones they see. An adaptive
procedure finds, per condition, the strength at which a line is found. Strength is an Oklab distance
for the straight test lines, and a multiple of the real color change for lines taken from an image
(vision_lines.json: cross profiles of lines of the owner's 4096x4096 background, scaled to 1024)."""

import argparse
import json
import pathlib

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
const $ = id => document.getElementById(id), KEY = 'vision-marks-1';
let states, order, done, log, round = null;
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
  round = {i, marks, wrong: 0, shown: performance.now(), over: false};
  $('count').textContent = `round ${done + 1} of ${order.length}`;
  $('go').textContent = 'I see no more';
  $('res').textContent = '';
}
function stroke(pts, at, colour, dash, shift) {
  ctx.strokeStyle = colour; ctx.lineWidth = 2; ctx.setLineDash(dash); ctx.beginPath();
  pts.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](at[0] + p[0], at[1] + p[1] + shift));
  ctx.stroke(); ctx.setLineDash([]);
}
function click(x, y) {
  if (!round || round.over) return;
  const hit = round.marks.find(m => nearest(m.pts, x - m.at[0], y - m.at[1]).d < 45);
  if (hit && !hit.found) { hit.found = 1; hit.ms = Math.round(performance.now() - round.shown); stroke(hit.pts, hit.at, '#000', [], 0); }
  else if (!hit) { round.wrong++; ctx.strokeStyle = '#000'; ctx.lineWidth = 2; ctx.beginPath();
    ctx.moveTo(x - 7, y - 7); ctx.lineTo(x + 7, y + 7); ctx.moveTo(x + 7, y - 7); ctx.lineTo(x - 7, y + 7); ctx.stroke(); }
}
function end() { // first press reveals the missed lines, the second starts the next round
  if (!round) return;
  if (round.over) { round = null; return next(); }
  round.over = true;
  const {i, marks, wrong, shown} = round, c = CONDS[i], secs = ((performance.now() - shown) / 1000).toFixed(1);
  for (const m of marks) {
    log.push([done + 1, c.name, m.d.toFixed(4), m.found, m.ms, wrong, secs, m.at.map(Math.round).join(' '),
              new Date().toISOString(), devicePixelRatio].join(','));
    update(c, states[i], m.d, !!m.found);
    if (!m.found) stroke(m.pts, m.at, '#000', [8, 6], 0);
  }
  done++;
  localStorage.setItem(KEY, JSON.stringify({states, order, done, log}));
  $('res').textContent = `${marks.filter(m => m.found).length} of ${marks.length} found` + (wrong ? `, ${wrong} wrong clicks` : '');
  $('go').textContent = 'Next';
}
function report() {
  return 'condition,threshold,unit,lines\n' + CONDS.map((c, i) =>
      `${c.name},${c.image ? estimate(c, states[i]).toFixed(2) : (1000 * estimate(c, states[i])).toFixed(1)},` +
      `${c.image ? 'x the real line' : 'Oklab x1000'},${states[i].n}`).join('\n') +
    '\n\nround,condition,strength,found,ms,wrong_in_round,round_seconds,centre,time,pixel_ratio\n' + log.join('\n') + '\n';
}
function finish() {
  round = null; $('play').hidden = true; $('end').hidden = false;
  $('save').href = URL.createObjectURL(new Blob([report()], {type: 'text/plain'}));
  $('save').download = 'vision_' + new Date().toISOString().replace(/[:.]/g, '-') + '.txt';
}
function start(resume) {
  const saved = resume && JSON.parse(localStorage.getItem(KEY) || 'null');
  if (saved) ({states, order, done, log} = saved);
  else { states = CONDS.map(newState); order = plan(); done = 0; log = []; }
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
<p>Each round has a few soft lines. Click every one you see, then press "I see no more".<br>
Missed lines are then shown dashed. Some are meant to be nearly invisible. About 4 minutes.</p>
<p><b>Set your usual brightness first.</b> Look as you normally do.</p>
<button id="start">Start</button><button id="resume">Resume</button></div>
<div id="play" hidden><canvas id="c" width="1200" height="700"></canvas><br>
<button id="go"></button> <span id="count"></span> <span id="res"></span> <button id="stop">Stop</button></div>
<div id="end" hidden><h2>Done</h2><a id="save">Save results as file</a></div>
<script>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="HTML file to write")
    args = parser.parse_args()
    lines = (pathlib.Path(__file__).parent / "vision_lines.json").read_text()
    data = f"const LINES = {lines};\nconst STRAIGHT = {json.dumps(STRAIGHT)};\n"
    pathlib.Path(args.output).write_text(HTML + data + JS + "</script>\n")


if __name__ == "__main__":
    main()
