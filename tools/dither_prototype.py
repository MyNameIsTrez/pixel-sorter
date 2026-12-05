# Rearrange only the fine grain. The target is a smoothed copy of the input, frozen, so large shapes
# cannot move; pixels swap with nearby ones when that lowers |G(image - target)|^2 for a small Gaussian G.
# The loop runs in build/pixel-grain when that has been built, and on the CPU (about 15 times slower) otherwise.
import sys,time,subprocess,tempfile,numpy as np,cv2
from pathlib import Path
GRAIN=Path(__file__).resolve().parent.parent/'build'/'pixel-grain'
def lab(i): return cv2.cvtColor(i.astype(np.float32)/255,cv2.COLOR_BGR2Lab)
def run(src,dst,sigma=0.7,target_sigma=4.0,rounds=3000,reach=3,seed=0,kernel=None):
    im=cv2.imread(src); H,W=im.shape[:2]; x=lab(im).astype(np.float32); px=im.copy()
    T=cv2.GaussianBlur(x,(0,0),target_sigma)
    r=int(3*sigma)+1; k=cv2.getGaussianKernel(2*r+1,sigma,cv2.CV_32F)[:,0] if kernel is None else np.array(kernel,np.float32)
    auto=np.convolve(k,k); c=len(auto)//2
    A=lambda dy,dx: auto[c+dy]*auto[c+dx] if abs(dy)<=c and abs(dx)<=c else 0.0
    step=2*c+reach+1  # pairs further apart than this do not interact, so each round's exact changes add up
    rng=np.random.default_rng(seed); t=time.time()
    offs=[(dy,dx) for dy in range(-reach,reach+1) for dx in range(-reach,reach+1) if (dy,dx)!=(0,0)]
    E=x-T; taken=0
    def error(): F=cv2.sepFilter2D(x-T,-1,k,k); return round(float((F*F).sum(2).mean()),4)
    cpu_rounds=rounds
    if GRAIN.exists():
        # the same random choices as the CPU loop below, so only rounding differs
        moves=[]
        for it in range(rounds):
            dy,dx=offs[rng.integers(len(offs))]; oy,ox=rng.integers(step,size=2); moves.append((dy,dx,oy,ox,step))
        print('filtered error before',error(),flush=True)
        with tempfile.TemporaryDirectory() as d:
            files=[d+'/'+n+'.npy' for n in ('image','target','auto','moves','order')]
            for f,a in zip(files,(x,T,auto.astype(np.float32),np.array(moves,np.int32))): np.save(f,np.ascontiguousarray(a))
            subprocess.run([str(GRAIN),*files],check=True)
            order=np.load(files[4]).ravel()
        for a in (x,px): a[...]=a.reshape(H*W,-1)[order].reshape(a.shape)
        print('filtered error after',error(),round(time.time()-t),'s',flush=True)
        cpu_rounds=0
    for it in range(cpu_rounds):
        # R = autocorrelated error: half the gradient of the energy
        R=cv2.sepFilter2D(E,-1,auto.astype(np.float32),auto.astype(np.float32),borderType=cv2.BORDER_REFLECT)
        dy,dx=offs[rng.integers(len(offs))]; oy,ox=rng.integers(step,size=2)
        ys=np.arange(oy,H,step); xs=np.arange(ox,W,step)
        ys=ys[(ys+dy>=0)&(ys+dy<H)]; xs=xs[(xs+dx>=0)&(xs+dx<W)]
        p=np.ix_(ys,xs); q=np.ix_(ys+dy,xs+dx)
        v=x[q]-x[p]
        d=2*(v*(R[p]-R[q])).sum(2)+2*(v*v).sum(2)*(A(0,0)-A(dy,dx))
        i,j=np.nonzero(d<0); py,pxx=ys[i],xs[j]; qy,qx=py+dy,pxx+dx; taken+=len(i)
        for a in (x,px):
            tmp=a[py,pxx].copy(); a[py,pxx]=a[qy,qx]; a[qy,qx]=tmp
        E[py,pxx]=x[py,pxx]-T[py,pxx]; E[qy,qx]=x[qy,qx]-T[qy,qx]
        if it%(rounds//5)==0:
            F=cv2.sepFilter2D(E,-1,k,k); print(it,'filtered error',round(float((F*F).sum(2).mean()),4),'swaps',taken,round(time.time()-t),'s',flush=True)
    cv2.imwrite(dst,px)
    u=lambda i: np.sort((i.reshape(-1,3).astype(np.uint32)*np.array([1,256,65536],np.uint32)).sum(1))
    assert np.array_equal(u(im),u(px))
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
