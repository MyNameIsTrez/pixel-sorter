# designed starting plans: hue as the angle around a centre, so that every hue is one slice
import os, sys, cv2, numpy as np
sys.argv = ["wheel", "x", "1"]
exec(open(os.path.expanduser('~/agent-workspaces/pixel-sorter-bench/night/night.py')).read().split('limit = ')[0])
O = Path(B + 'wheel')
y, x = (np.mgrid[0:200, 0:320].astype(np.float32) + .5)
def wheel(cx, cy, centre):
    dx, dy = (x - cx * 320) / 160, (y - cy * 200) / 100
    hue = (np.degrees(np.arctan2(dy, dx)) % 360) / 2
    r = np.sqrt(dx ** 2 + dy ** 2); r = r / np.percentile(r, 99)
    inner, outer = np.clip(r * 2, 0, 1), np.clip((r - .5) * 2, 0, 1)
    if centre == 'white': s, v = inner, 1 - outer
    else: s, v = 1 - outer, inner                      # black in the middle, white at the rim
    return cv2.cvtColor(np.dstack([hue, s * 255, np.clip(v, 0, 1) * 255]).astype(np.uint8), cv2.COLOR_HSV2BGR)
plans = {'white_mid': wheel(.5, .5, 'white'), 'black_mid': wheel(.5, .5, 'black'), 'white_low': wheel(.35, .65, 'white'),
         'white_corner': wheel(0, 1, 'white'), 'black_corner': wheel(1, 1, 'black'), 'white_side': wheel(.15, .5, 'white')}
tiles = []
for name, plan in plans.items():
    cv2.imwrite(str(O / (name + '_plan.png')), plan)
    m = layout.board(str(O / (name + '_plan.png'))); np.save(O / (name + '.npy'), m)
    im = sort(m); cv2.imwrite(str(O / (name + '.png')), im)
    v, b = stray(im), bend(im)
    print(name, 'stray %.4f bend %.3f' % (v, b), flush=True)
    t = cv2.resize(im, (480, 300), interpolation=cv2.INTER_CUBIC); cv2.putText(t, name, (8, 290), 0, .6, (255, 255, 255), 2); tiles.append(t)
sheet = [np.hstack([tiles[i], np.full((300, 8, 3), 255, np.uint8), tiles[i + 1]]) for i in (0, 2, 4)]
cv2.imwrite(str(O / 'sheet.png'), np.vstack([p for r in sheet for p in (r, np.full((8, 968, 3), 255, np.uint8))]))
