#!/usr/bin/env python3
"""Writes a page showing two whole images one at a time, where the owner picks the better one, then traces creases.

The choice comes first, since the traced lines make the images hard to compare.

With one image there is nothing to choose, and the page only collects traces.

usage: pair_test.py [--size N] page.html A.png [B.png]

--size is the width in pixels of the images on the page (default 1024). Set it to the size they are shown at, so that
fine grain is not resampled twice. The height follows A's shape. Strokes are saved in coordinates where the image is
1024 wide, at any size.
"""
import base64
import sys

import cv2

PAGE = """<!doctype html><meta charset="utf-8"><title>Which background is better?</title>
<body style="background:#000;color:#ccc;font:16px sans-serif;text-align:center;user-select:none;margin:8px">
<div><button id="a">Show A</button> <button id="b">Show B</button> <b id="now"></b> &nbsp;
<span id="ask"><b>Which looks better?</b> <button id="pickA">A looks better</button> <button id="pickB">B looks better</button></span>
<span id="trace" hidden>Hold the left button to trace creases. <button id="undo">Undo</button>
<button id="save">Save</button></span></div>
<canvas id="c" width="SIZE" height="TALL" style="touch-action:none;margin-top:6px"></canvas>
<script>
const KEY = KEYNAME, $ = i => document.getElementById(i), cv = $('c'), ctx = cv.getContext('2d');
const images = IMAGES.map(s => { const i = new Image(); i.src = 'data:image/png;base64,' + s; return i; });
const state = JSON.parse(localStorage.getItem(KEY) || '{"strokes": [], "looks": [], "choice": null}');
let side = 0, pen = null;
const H = 1024 * cv.height / cv.width; // the image height in stroke coordinates, 1024 wide
ctx.scale(cv.width / 1024, cv.width / 1024);
const store = () => localStorage.setItem(KEY, JSON.stringify(state));
function size() {
  const w = Math.min(innerWidth - 16, (innerHeight - 60) * 1024 / H);
  cv.style.width = w + 'px';
  cv.style.height = w * H / 1024 + 'px';
}
function draw() {
  $('now').textContent = 'Showing ' + 'AB'[side];
  ctx.drawImage(images[side], 0, 0, 1024, H);
  ctx.strokeStyle = '#000';
  ctx.lineWidth = 2;
  for (const s of [...state.strokes, ...(pen ? [pen] : [])]) {
    if (s.side !== side) continue;
    ctx.beginPath();
    s.points.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](...p));
    ctx.stroke();
  }
}
function show(s) { release(); side = s; state.looks.push(['AB'[s], Date.now()]); store(); draw(); }
const where = e => { const r = cv.getBoundingClientRect(); return [Math.round((e.clientX - r.left) * 1024 / r.width), Math.round((e.clientY - r.top) * H / r.height)]; };
function release() {
  if (pen && pen.points.length > 2) { state.strokes.push(pen); store(); }
  pen = null;
  draw();
}
cv.onpointerdown = e => { if (state.choice && e.button === 0) { cv.setPointerCapture(e.pointerId); pen = {side, time: Date.now(), points: [where(e)]}; } };
cv.onpointermove = e => {
  if (!pen) return;
  const [x, y] = where(e);
  if (x < 0 || x >= 1024 || y < 0 || y >= H) return release(); // leaving the image ends the stroke
  pen.points.push([x, y]);
  draw();
};
cv.onpointerup = cv.onpointercancel = release;
$('a').onclick = () => show(0);
$('b').onclick = () => show(1);
$('undo').onclick = () => { // the last stroke on the image being shown
  const i = state.strokes.map(s => s.side).lastIndexOf(side);
  if (i >= 0) state.strokes.splice(i, 1);
  store();
  draw();
};
function stage() { $('ask').hidden = !!state.choice; $('trace').hidden = !state.choice; }
if (images.length === 1) { // nothing to compare
  state.choice = 'A';
  $('a').hidden = $('b').hidden = $('now').hidden = true;
}
function pick(choice) {
  state.choice = choice;
  state.chosen = Date.now();
  store();
  stage();
}
function save() {
  const lines = ['choice,' + state.choice, 'chosen,' + state.chosen, 'pixel_ratio,' + devicePixelRatio, 'canvas_css,' + cv.style.width,
                 'looks,' + state.looks.map(l => l.join(' ')).join(';'), 'side,time,points',
                 ...state.strokes.map(s => ['AB'[s.side], s.time, s.points.map(p => p.join(' ')).join(';')].join(','))];
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n') + '\\n']));
  a.download = FILE + new Date().toISOString().replace(/[:.]/g, '-') + '.txt';
  a.click();
}
$('pickA').onclick = () => pick('A');
$('pickB').onclick = () => pick('B');
$('save').onclick = save;
stage();
onresize = size;
size();
// load events rather than decode(), which left a page of two large images black
const loaded = i => new Promise((ok, no) => i.complete ? ok() : (i.onload = ok, i.onerror = no));
Promise.all(images.map(loaded)).then(() => show(0), () => { $('now').textContent = 'The images did not load'; });
</script>
"""


def main():
    args, size = sys.argv[1:], 1024
    if args[:1] == ["--size"] and len(args) > 1:
        size, args = int(args[1]), args[2:]
    if len(args) not in (2, 3):
        raise SystemExit(__doc__)
    page, name = args[0], args[0].rsplit("/", 1)[-1].removesuffix(".html")
    images, tall = [], None
    for path in args[1:]:
        image = cv2.imread(path)
        if image is None:
            raise SystemExit(f"cannot read {path}")
        tall = tall or round(size * image.shape[0] / image.shape[1])
        small = cv2.resize(image, (size, tall), interpolation=cv2.INTER_AREA)
        images.append(base64.b64encode(cv2.imencode(".png", small)[1]).decode())
    head = f"const IMAGES = {images}, FILE = 'vision_{name}_';\n"
    with open(page, "w") as f:
        template = PAGE.replace("KEYNAME", f"'vision-{name}-2'").replace("SIZE", str(size)).replace("TALL", str(tall))
        f.write(template.replace("<script>\n", "<script>\n" + head, 1))  # last, so the image data stays untouched


if __name__ == "__main__":
    main()
