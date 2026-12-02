import numpy as np, sys
from skimage.color import rgb2lab
N, R = 256, 8
def box(a):  # clipped window sum, including the center
    p = np.pad(a, ((R+1, R), (R+1, R), (0, 0))).cumsum(0).cumsum(1)
    k = 2*R+1
    return p[k:, k:] - p[:-k, k:] - p[k:, :-k] + p[:-k, :-k]
c = box(np.ones((N, N, 1))) - 1
K = lambda x: (box(x) - x) / c
KT = lambda r: box(r / c) - r / c
score = lambda x: ((x - K(x))**2).sum(2).mean()
x0 = rgb2lab(np.random.default_rng(1).random((N, N, 3)))
for seed in [1, 2, 3]:
  rng = np.random.default_rng(seed); x = x0.copy().reshape(-1, 3); M = N*N
  def run(rule, attempts):
    for step in range(int(attempts*4)):
        img = x.reshape(N, N, 3); r = img - K(img)
        h = (-K(img) if rule == 'current' else r - KT(r)).reshape(-1, 3)
        p = rng.permutation(M)[:M//4//2*2]; i, j = p[::2], p[1::2]
        d = x[j] - x[i]
        delta = (d*(h[i]-h[j])).sum(1) + (0 if rule == 'current' else (d*d).sum(1))
        m = delta < 0; i, j = i[m], j[m]; t = x[i].copy(); x[i] = x[j]; x[j] = t
    print(seed, rule, attempts, round(float(score(x.reshape(N,N,3))), 2), flush=True)
  run('current', 500)
  saved = x.copy(); state = rng.bit_generator.state
  run('current', 250)
  x[:] = saved; rng.bit_generator.state = state
  run('exact', 250)
