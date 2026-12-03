import numpy as np, subprocess, sys
from scipy.ndimage import gaussian_filter
T='/home/trez/.claude/jobs/5587da18/tmp/'
base=np.load(T+'c512.npy'); N=8000*262144
modes={'clipped':'sorter_b0','mirrored':'sorter_b1','wrapped':'sorter_b2'}
K=12
for k in range(K):
    np.save(T+f'edge/in{k}.npy',np.ascontiguousarray(np.random.default_rng(100+k).permutation(base.reshape(-1,base.shape[2])).reshape(base.shape)))
res={}
for r in (48,64,96):
  for m,b in modes.items():
    prof=np.zeros(510)
    for k in range(K):
        subprocess.run([T+b,T+f'edge/in{k}.npy',T+'edge/out.npy','-k',str(r),'--cuda-lightness-weight','16','-s','100000','--seed','1','--max-attempted-swaps',str(N),'--cuda-anneal-temperature','1e8','--cuda-anneal-half-life',str(N//12)],check=True,stdout=subprocess.DEVNULL)
        a=np.load(T+'edge/out.npy')[...,:3].astype(float)/300
        g=gaussian_filter(a,(3,3,0))
        for ax in (0,1):
            d2=np.diff(g,2,axis=ax)
            prof+=np.linalg.norm(d2,axis=2).mean(axis=1-ax)
    prof/=2*K
    p=(prof[:255]+prof[::-1][:255])/2   # index i is distance i+1 from the edge
    res[f'{m}_{r}']=p
    near=lambda c: p[c-5:c+4].mean()
    print(m,r,' '.join(f'at{c}: {near(c)/((near(c-14)+near(c+14))/2):.2f}' for c in (48,64,96)),flush=True)
np.savez(T+'edge/profiles.npz',**res)
