import numpy as np,subprocess,sys,cv2
S='/tmp/claude-1000/s/489597098057/scratchpad/pal'; a=np.load(S+'/pal.npy'); h,w=a.shape[:2]
lab=(a[...,:3].astype(np.float32)/30000-0.5)*100; op=(a[...,3]==255)
lab.tofile(S+'/in.bin'); open(S+'/in.bin','ab').write(op.astype(np.uint8).tobytes())
px=a.reshape(-1,4)[op.ravel()]; plab=lab.reshape(-1,3)[op.ravel()]
def judge(f,r): return float(subprocess.run(['build/judge','--kernel-radius',str(r),'--reference',S+'/pal.npy',f],capture_output=True,text=True,check=True).stdout.split(',')[-1])
def anneal(name,weights,seed,moves=3_000_000,T0=3.0,T1=0.003):
    r=subprocess.run([S+'/anneal',S+'/in.bin',str(w),str(h),str(moves),str(T0),str(T1),str(seed),S+'/out.bin']+[f'{k}:{v}' for k,v in weights],capture_output=True,text=True,check=True)
    out=np.fromfile(S+'/out.bin',np.float32).reshape(-1,3); res=a.reshape(-1,4).copy()
    for p in np.flatnonzero(op.ravel()):
        j=np.argmin(((plab-out[p])**2).sum(1)); res[p]=px[j]
    np.save(f'{S}/{name}.npy',res.reshape(a.shape)); return float(r.stdout)
