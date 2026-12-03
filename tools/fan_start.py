# fan.py in out fraction: hue by angle around the bottom-right corner, lightness by distance; only `fraction` of pixels
import sys, numpy as np
a=np.load(sys.argv[1]); h,w,c=a.shape; px=a.reshape(-1,c); n=len(px); p=float(sys.argv[3])
yy,xx=np.divmod(np.arange(n),w); dy=h-1-yy; dx=w-1-xx
ang=np.arctan2(dy,dx); rad=np.hypot(dy,dx)
rng=np.random.default_rng(5)
chosen=np.flatnonzero(rng.random(n)<p); m=len(chosen); k=256; edges=np.linspace(0,m,k+1).astype(int)
pos=chosen[np.argsort(ang[chosen],kind='stable')]
cols=px[chosen]
hue=np.arctan2(cols[:,2].astype(float)-15000,cols[:,1].astype(float)-15000)
cols=cols[np.argsort(hue,kind='stable')]
out=px.copy()
for i in range(k):
    s=slice(edges[i],edges[i+1])
    ps=pos[s]; cs=cols[s]
    out[ps[np.argsort(rad[ps],kind='stable')]]=cs[np.argsort(cs[:,0],kind='stable')]
np.save(sys.argv[2],out.reshape(a.shape))
