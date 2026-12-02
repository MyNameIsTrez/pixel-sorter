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
for rule in ['current', 'exact']:
  for frac in [1.0, 0.25]:
    rng = np.random.default_rng(2); x = x0.copy().reshape(-1, 3); M = N*N; done = 0; nxt = 10
    while done < 1000:  # attempted swaps per pixel
        img = x.reshape(N, N, 3)
        r = img - K(img)
        h = (-K(img) if rule == 'current' else r - KT(r)).reshape(-1, 3)
        p = rng.permutation(M)[:int(M*frac)//2*2]; i, j = p[::2], p[1::2]
        d = x[j] - x[i]
        if rule == 'current':   # 2 (p1-p2).(a1-a2)
            delta = (d * (h[i] - h[j])).sum(1)
        else:                   # first order change of the judged score, plus each pixel's own term
            delta = 2*(d * (h[i] - h[j])).sum(1) + 2*(d*d).sum(1)
        a = delta < 0
        i, j = i[a], j[a]; tmp = x[i].copy(); x[i] = x[j]; x[j] = tmp
        done += frac/2
        if done >= nxt:
            print(rule, frac, f"{done:.0f} attempts/pixel score {score(x.reshape(N,N,3)):.2f} accepted last {a.mean():.4f}", flush=True); nxt *= 10
    print(rule, frac, 'final', score(x.reshape(N,N,3)), flush=True)
