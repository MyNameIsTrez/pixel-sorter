#!/usr/bin/env python3
"""Page showing one real tile at a time, at native size, on which the owner draws everything that bothers them.

usage: trace_tiles.py [--hard] page.html image.png [image.png ...]

--hard asks for hard edges only, and keeps its strokes apart from the first kind of page.

Each image is cut into its four quadrants; the tiles are shown in a fixed shuffled order. The saved file has
one row per stroke: tile number, image, quadrant column and row, ms, points in tile pixels.
"""
import base64
import json
import random
import sys

import cv2

PAGE = """<!doctype html><meta charset="utf-8"><title>Draw what bothers you</title>
<body style="background:#000;color:#ccc;font:16px sans-serif;text-align:center;user-select:none;margin:4px">
<div><span id="count"></span> Draw over everything that bothers you (hold the left button).
<button id="undo">Undo</button> <button id="next">Next</button> <button id="save">Save results as file</button></div>
<canvas id="c" style="touch-action:none"></canvas>
<script>
const KEY = 'trace-tiles-1', $ = i => document.getElementById(i), cv = $('c'), ctx = cv.getContext('2d');
const S = JSON.parse(localStorage.getItem(KEY) || '{"tile":0,"strokes":[]}');
const images = TILES.map(t => { const i = new Image(); i.src = 'data:image/png;base64,' + t.png; return i; });
let pen = null, shown = 0;
const store = () => localStorage.setItem(KEY, JSON.stringify(S));
function line(points) {
  for (const [style, width] of [['#fff', 4], ['#000', 2]]) {
    ctx.strokeStyle = style; ctx.lineWidth = width; ctx.beginPath(); ctx.moveTo(...points[0]);
    for (const p of points) ctx.lineTo(...p);
    ctx.stroke();
  }
}
function draw() {
  const done = S.tile >= TILES.length;
  $('count').textContent = done ? 'Done. Click "Save results as file".' : `${S.tile + 1} of ${TILES.length}.`;
  cv.hidden = done;
  if (done) return;
  const i = images[S.tile];
  cv.width = i.width; cv.height = i.height;
  cv.style.width = i.width / devicePixelRatio + 'px';
  ctx.drawImage(i, 0, 0);
  S.strokes.filter(s => s.tile === S.tile).forEach(s => line(s.points));
}
const where = e => { const r = cv.getBoundingClientRect(); return [Math.round((e.clientX - r.left) * cv.width / r.width), Math.round((e.clientY - r.top) * cv.height / r.height)]; };
cv.onpointerdown = e => { if (e.button !== 0) return; cv.setPointerCapture(e.pointerId); pen = [where(e)]; };
cv.onpointermove = e => { if (pen) { pen.push(where(e)); line(pen.slice(-2)); } };
cv.onpointerup = cv.onpointercancel = () => {
  if (pen && pen.length > 2) { S.strokes.push({tile: S.tile, ms: Math.round(performance.now() - shown), points: pen}); store(); }
  pen = null; draw();
};
$('undo').onclick = () => {
  if (S.strokes.length && S.strokes[S.strokes.length - 1].tile === S.tile) S.strokes.pop();
  else if (S.tile > 0) S.tile--;
  store(); draw();
};
$('next').onclick = () => { if (S.tile < TILES.length) S.tile++; shown = performance.now(); store(); draw(); };
$('save').onclick = () => {
  const rows = S.strokes.map(s => [s.tile, TILES[s.tile].name, TILES[s.tile].column, TILES[s.tile].row, s.ms, s.points.map(p => p.join(' ')).join(';')]);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['tiles_seen,' + S.tile + '\\ntile,image,column,row,ms,points\\n' + rows.join('\\n') + '\\n']));
  a.download = 'vision_tiles_' + new Date().toISOString().replace(/[:.]/g, '-') + '.txt';
  a.click();
};
Promise.all(images.map(i => i.complete || new Promise(r => i.onload = r))).then(draw);
</script>
"""


def main():
    page = PAGE
    if "--hard" in sys.argv:
        sys.argv.remove("--hard")
        for a, b in (("Draw over everything that bothers you", "Draw only where you see a hard edge"),
                     ("'trace-tiles-1'", "'trace-tiles-hard-1'"), ("'vision_tiles_'", "'vision_hard_'")):
            assert a in page, a
            page = page.replace(a, b)
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    tiles = []
    for path in sys.argv[2:]:
        image = cv2.imread(path)
        if image is None:
            raise SystemExit(f"cannot read {path}")
        h, w = image.shape[0] // 2, image.shape[1] // 2
        for row in range(2):
            for column in range(2):
                png = cv2.imencode(".png", image[row * h:(row + 1) * h, column * w:(column + 1) * w])[1]
                tiles.append({"name": path.rsplit("/", 1)[-1], "column": column, "row": row, "png": base64.b64encode(png).decode()})
    random.Random(1).shuffle(tiles)
    with open(sys.argv[1], "w") as f:
        f.write(page.replace("<script>\n", f"<script>\nconst TILES = {json.dumps(tiles)};\n", 1))


if __name__ == "__main__":
    main()
