import numpy as np, subprocess
from PIL import Image
T='/home/trez/.claude/jobs/5587da18/tmp/cam/'; B='/home/trez/Programming/pixel-sorter/build/'
im=Image.open('/home/trez/Programming/pixel-sorter/input/elephant.png').convert('RGB')
W,H=320,180
s=max((W+80)/im.width,H/im.height); im=im.resize((round(im.width*s),round(im.height*s)),Image.LANCZOS)
rng=np.random.default_rng(1)
def frame(i):
    a=np.array(im.crop((4*i,0,4*i+W,H))).astype(float)+rng.normal(0,3,(H,W,3))
    Image.fromarray(a.clip(0,255).astype(np.uint8)).save(T+f'f{i}.png')
    subprocess.run([B+'pixel-convert',T+f'f{i}.png',T+f'f{i}.npy'],check=True,stdout=subprocess.DEVNULL)
    return np.load(T+f'f{i}.npy')
def morton(p):
    v=(p[:,:3]>>6).astype(np.uint64); k=np.zeros(len(p),np.uint64)
    for bit in range(9,-1,-1):
        for c in range(3): k=(k<<1)|((v[:,c]>>bit)&1)
    return k
def sort(a,attempts,seed):
    np.save(T+'in.npy',a)
    subprocess.run([B+'pixel-sorter-cuda',T+'in.npy',T+'out.npy','-k','15','-s','100000','--seed',str(seed),'--max-attempted-swaps',str(attempts)],check=True,stdout=subprocess.DEVNULL)
    return np.load(T+'out.npy')
def score(ref,out):
    np.save(T+'r.npy',ref); np.save(T+'o.npy',out)
    r=subprocess.run([B+'judge','--kernel-radius','15','--reference',T+'r.npy',T+'o.npy'],check=True,capture_output=True,text=True)
    return float(r.stdout.strip().split(',')[-1])
frames=[frame(i) for i in range(11)]
for att in (2_000_000,10_000_000,50_000_000):
  for seed in (1,2):
    prev=sort(frames[0],att,seed); cold=[]; warm=[]; moved=[]
    for i,f in enumerate(frames[1:],1):
        c=sort(f,att,seed+i); cold.append(score(f,c))
        px=f.reshape(-1,f.shape[2]); old=prev.reshape(-1,f.shape[2])
        start=np.empty_like(px); start[np.argsort(morton(old),kind='stable')]=px[np.argsort(morton(px),kind='stable')]
        w=sort(start.reshape(f.shape),att,seed+i); warm.append(score(f,w))
        moved.append((np.abs(w[...,:3].astype(float)-prev[...,:3]).mean()/300, np.abs(c[...,:3].astype(float)-prevc[...,:3]).mean()/300 if i>1 else np.nan))
        prev=w; prevc=c
        if i==10 and seed==1: np.save(T+f'cold{att}.npy',c); np.save(T+f'warm{att}.npy',w)
    m=np.nanmean(moved,axis=0)
    print(f'{att:>9} seed {seed}: cold {np.mean(cold):.2f}  warm {np.mean(warm):.2f}  frame-to-frame change warm {m[0]:.2f} cold {m[1]:.2f}',flush=True)
for att in (2_000_000,10_000_000,50_000_000):
    for n in ('cold','warm'): subprocess.run([B+'pixel-convert',T+f'{n}{att}.npy',T+f'{n}{att}.png'],check=True,stdout=subprocess.DEVNULL)
c=Image.new('RGB',(3*970,2*550),'white')
for i,att in enumerate((2_000_000,10_000_000,50_000_000)):
    for j,n in enumerate(('cold','warm')): c.paste(Image.open(T+f'{n}{att}.png').convert('RGB').resize((960,540),Image.NEAREST),(i*970,j*550))
c.save(T+'sheet.png')
