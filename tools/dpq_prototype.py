# Distance Preservation Quality (Barthel et al., arXiv 2205.04255, eq. 12, "-" tie variant),
# estimated from random query pixels, with wrapped 2D distances and Oklab color distances.
import numpy as np, subprocess, os
P='/home/trez/Programming/pixel-sorter/build/pixel-convert'
def dpq(x,queries=200,ps=(2,16)):
    n=x.shape[0]; c=x.reshape(-1,3).astype(np.float32)
    d=np.minimum(np.arange(n),n-np.arange(n)); d2=(d[:,None]**2+d[None,:]**2)
    sum2=0; sumhd=0
    for q in np.random.default_rng(1).choice(n*n,queries,replace=False):
        hd=np.sqrt(((c-c[q])**2).sum(1))
        g=np.roll(d2,(q//n,q%n),(0,1)).ravel()
        total=np.bincount(g,weights=hd); count=np.bincount(g); k=count>0
        by2d=np.repeat(total[k]/count[k],count[k])[1:]          # drop the pixel itself
        byhd=np.sort(hd)[1:]
        ks=np.arange(1,n*n)
        sum2=sum2+np.cumsum(by2d)/ks; sumhd=sumhd+np.cumsum(byhd)/ks
    D2=sum2/queries; DH=sumhd/queries; mean=D2[-1]
    a=np.maximum((mean-D2)/mean,0); b=(mean-DH)/mean
    return [(np.linalg.norm(a,p)/np.linalg.norm(b,p)) for p in ps]
def raw(f): return np.fromfile(f,np.uint16).reshape(512,512,4)[...,:3]/300.0
def png(f):
    subprocess.run([P,f,'dpq.npy'],check=True,stdout=subprocess.DEVNULL)
    x=np.load('dpq.npy')[...,:3]/300.0; os.remove('dpq.npy'); return x
def show(name,x,q): v=dpq(x,q); print(f'{name:16s} DPQ_2 {v[0]:.4f}  DPQ_16 {v[1]:.4f}',flush=True)
show('shuffled',raw('in.raw'),200)
show('blur3_0.4s',raw('tb_3_3000_1.raw'),200)
show('blur3_9s',raw('tb_3_100000_1.raw'),200)
for s in ['0.5','0.5_400k','1','3','16','64','128']: show('1024 blur_'+s,png(f'blur_{s}.png'),60)
