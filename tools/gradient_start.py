# Arranges an image's pixels in a two-way gradient, as a starting point for the sorter: python tools/gradient_start.py in.npy out.npy
import sys, numpy as np
a = np.load(sys.argv[1]); h, w = a.shape[:2]
p = a.reshape(-1, a.shape[2])
p = p[np.argsort(p[:, 1], kind='stable')]            # by a, which becomes x
cols = p.reshape(w, h, -1)
cols = np.stack([c[np.argsort(c[:, 2], kind='stable')] for c in cols])  # by b within a column, which becomes y
np.save(sys.argv[2], np.ascontiguousarray(cols.transpose(1, 0, 2)))
