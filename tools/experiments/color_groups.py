"""Tries color group reassignment moves on a stalled sort, scored exactly like the judge.

Usage: color_groups.py sorted.npy kernel_radius trials
"""
import sys, time
import numpy as np

path, radius, trials = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
image = np.load(path)
h, w = image.shape[:2]
x = image[..., :3].astype(np.float32) / 82

def box(v):
    for axis in (0, 1):
        n = v.shape[axis]
        s = np.cumsum(v, axis=axis, dtype=np.float64)
        s = np.concatenate([np.zeros_like(s.take([0], axis)), s], axis)
        i = np.arange(n)
        v = s.take(np.minimum(i + radius + 1, n), axis) - s.take(np.maximum(i - radius, 0), axis)
    return v.astype(np.float32)

count = box(np.ones((h, w, 1), np.float32))
residual = lambda x: x - box(x) / count
energy = lambda r: float((r * r).sum(dtype=np.float64)) / (h * w)

rng = np.random.default_rng(1)
r = residual(x)
best = energy(r)
print("start", best)
flat = x.reshape(-1, 3)
sizes, etas, fractions = [1000, 10000, 100000], [0.3, 1.0, 3.0, 10.0], [0.02, 0.2, 1.0]
stats = {}
gradient = None
for trial in range(trials):
    m, eta, f = sizes[rng.integers(3)], etas[rng.integers(4)], fractions[rng.integers(3)]
    if gradient is None:
        gradient = (r - box(r / count)).reshape(-1, 3)
    center = flat[rng.integers(len(flat))]
    group = np.argpartition(((flat - center) ** 2).sum(1), m - 1)[:m]
    group = group[rng.random(m) < f]
    colors = flat[group]
    axis = rng.normal(size=3) if trial % 2 else np.linalg.svd(colors - colors.mean(0), full_matrices=False)[2][0]
    axis = (axis / np.linalg.norm(axis)).astype(np.float32)
    wanted = colors @ axis - eta * (gradient[group] @ axis)
    candidate = flat.copy()
    candidate[group[np.argsort(wanted)]] = colors[np.argsort(colors @ axis)]
    new_r = residual(candidate.reshape(h, w, 3))
    e = energy(new_r)
    # The change splits exactly into the part the gradient predicts and the square of the change of the residual
    linear = 2 * float(((candidate - flat) * gradient).sum(dtype=np.float64)) / (h * w)
    s = stats.setdefault((m, eta, f), [0, 0, 0.0, 0.0, 0.0])
    s[0] += 1
    s[3] += linear
    s[4] += e - best
    if e < best:
        s[1] += 1
        s[2] += best - e
        best, r, flat, gradient = e, new_r, candidate, None
print("end", best)
for key, (tried, accepted, drop, linear, change) in sorted(stats.items()):
    print("group %6d eta %5.2f fraction %.2f: %3d/%3d accepted, drop %.4f, mean linear %+.4f, mean change %+.4f" % (*key, accepted, tried, drop, linear / tried, change / tried))
