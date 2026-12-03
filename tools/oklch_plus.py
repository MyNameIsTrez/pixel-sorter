# Experiment: remaps stored Oklab to Oklch+ (remap in out) and puts the original colors back after sorting (back sorted remapped original out)
import sys, numpy as np
mode, src = sys.argv[1], np.load(sys.argv[2])
if mode == 'remap':
    v = src[..., :3] / 30000 - 0.5
    L, a, b = v[..., 0], v[..., 1], v[..., 2]
    C = np.hypot(a, b); h = np.arctan2(b, a)
    C2 = C**0.87 / (C**0.87 + 0.34**0.87)
    out = src.copy()
    out[..., 0] = np.round((np.clip(L, 0, None)**0.73 + 0.5) * 30000)
    out[..., 1] = np.round((C2 * np.cos(h) + 0.5) * 30000)
    out[..., 2] = np.round((C2 * np.sin(h) + 0.5) * 30000)
    np.save(sys.argv[3], out)
else:  # put the original colors where the sorter moved their remapped versions: src=sorted, argv[3]=remapped, argv[4]=original
    remapped, original = np.load(sys.argv[3]).reshape(-1, 4), np.load(sys.argv[4]).reshape(-1, 4)
    s = src.reshape(-1, 4)
    key = lambda p: np.lexsort(p.T)
    out = np.empty_like(original); out[key(s)] = original[key(remapped)]
    assert (np.sort(s.view('u8').ravel()) == np.sort(remapped.view('u8').ravel())).all()
    np.save(sys.argv[5], out.reshape(src.shape))
