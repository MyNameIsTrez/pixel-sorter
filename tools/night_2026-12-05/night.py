# greedy search over board moves and local flows; every candidate is judged on what the sorter makes of it
import os, sys, subprocess, time, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, 'tools'); import layout
O0 = Path(os.path.expanduser('~/agent-workspaces/pixel-sorter-bench/night/work')); O0.mkdir(parents=True, exist_ok=True)
from multires import color_order
B = os.path.expanduser('~/agent-workspaces/pixel-sorter-bench/'); O = Path(B + 'night/work')
W, H = 320, 200
layout.run(layout.BUILD / 'pixel-convert', '--all-colors', O / 'all.npy')
c = np.load(O / 'all.npy').reshape(-1, 4); os.remove(O / 'all.npy'); c = c[color_order(c[:, :3])]
pixels = np.ascontiguousarray(c[np.linspace(0, len(c) - 1, W * H).astype(int)]); del c
np.random.default_rng(1).shuffle(pixels)

def sort(m):
    np.save(O / 'start.npy', layout.place(pixels.reshape(H, W, 4), m, 0.1, 1, W // 10))
    source = O / 'start.npy'
    for seed, (k, per) in enumerate(((W // 10, 19670), (W * 3 // 40, 59010)), 1):
        layout.run(layout.BUILD / 'pixel-sorter-cuda', source, O / 'sorted.npy', '-k', k, '--cuda-passes', 3,
                   '--cuda-mirror-borders', '--seed', seed, '-s', 100000, '--max-attempted-swaps', per * W * H)
        source = O / 'sorted.npy'
    layout.run(layout.BUILD / 'pixel-convert', O / 'sorted.npy', O / 'sorted.png')
    return cv2.imread(str(O / 'sorted.png'))

def to_map(im):
    cv2.imwrite(str(O / 'parent.png'), im)
    return layout.board(O / 'parent.png')

rng = np.random.default_rng(int(sys.argv[2]))
def mutate(m):
    if rng.random() < .5:  # walk a cycle of adjacent board squares
        path = [(rng.integers(16), rng.integers(10))]
        for _ in range(int(rng.integers(2, 9))):
            options = [(path[-1][0] + a, path[-1][1] + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            options = [p for p in options if 0 <= p[0] < 16 and 0 <= p[1] < 10 and p not in path]
            if not options: break
            path.append(options[rng.integers(len(options))])
        names = [chr(65 + a) + str(10 - b) for a, b in path]
        return layout.move(m, names, 3), 'cycle ' + ' '.join(names)
    n = len(m); y, x = np.mgrid[0:n, 0:n].astype(np.float32)  # push or whirl a round region
    cx, cy = rng.uniform(0, n, 2); r = float(rng.choice([12, 20, 32]))
    w = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (r / 2) ** 2)).astype(np.float32)
    if rng.random() < .5:
        dx, dy = rng.normal(0, r / 3, 2); mx, my = x - dx * w, y - dy * w; what = 'push %.0f %.0f %+.0f %+.0f r%.0f' % (cx, cy, dx, dy, r)
    else:
        a = rng.normal(0, 1.2) * w
        mx, my = cx + (x - cx) * np.cos(a) - (y - cy) * np.sin(a), cy + (x - cx) * np.sin(a) + (y - cy) * np.cos(a)
        what = 'whirl %.0f %.0f r%.0f' % (cx, cy, r)
    return cv2.remap(m, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), what

import grouping
exec(open(B + 'search2/validate.py').read().split('def labels')[0].split('B=')[0])
grid = (np.mgrid[0:24, 0:24, 0:24].reshape(3, -1).T[:, None] / 23).astype(np.float32)
colors = cv2.cvtColor(grid, cv2.COLOR_BGR2Lab).reshape(-1, 3)
centers = []
for k in (8, 12, 18, 24, 36):
    cv2.setRNGSeed(1)
    centers.append(cv2.kmeans(colors, k, None, (3, 50, .1), 3, cv2.KMEANS_PP_CENTERS)[2])
def stray(im):
    small = cv2.resize(im, (160, 100), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1), cv2.COLOR_BGR2Lab)
    values = []
    for c in centers:
        labels = np.argmin(((lab[..., None, :] - c) ** 2).sum(-1), -1)
        values.append(grouping.stray([labels == i for i in range(len(c))]))
    return float(np.mean(values))
def bend(im):
    lab = cv2.cvtColor(cv2.resize(im, (320, 200), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    lab = cv2.GaussianBlur(lab, (0, 0), 3)
    d = lambda x, y: cv2.Sobel(lab, cv2.CV_32F, x, y, ksize=3)
    xx, yy, xy = d(2, 0), d(0, 2), d(1, 1)
    return float(np.percentile(np.sqrt(((np.abs((xx + yy) / 2) + np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)) ** 2).sum(2)), 99))
limit = 1.15 * bend(cv2.imread(B + 'search2/g1280/final.png'))
name, start_map, seconds = sys.argv[1], sys.argv[4], float(sys.argv[3])
start = time.time()
best = sort(np.load(start_map)); value = first = stray(best); parent = to_map(best)
cv2.imwrite(B + 'night/%s.png' % name, best); np.save(B + 'night/%s.npy' % name, parent)
print(name, 'start', round(first, 4), 'bend', round(bend(best), 3), 'limit', round(limit, 3), flush=True)
tried = kept = 0
while time.time() - start < seconds:
    candidate, what = mutate(parent); tried += 1
    im = sort(candidate); v = stray(im)
    if v < value - .001 and bend(im) <= limit:
        value, best, kept = v, im, kept + 1; parent = to_map(best)
        cv2.imwrite(B + 'night/%s.png' % name, best); np.save(B + 'night/%s.npy' % name, parent)
        print(name, 'KEPT', tried, what, round(v, 4), round(bend(im), 3), flush=True)
print(name, 'done tried', tried, 'kept', kept, 'stray', round(first, 4), '->', round(value, 4), 'bend', round(bend(best), 3), flush=True)
with open(B + 'night/results.txt', 'a') as f:
    f.write('%.4f %.3f %s from %s\n' % (value, bend(best), name, start_map))
