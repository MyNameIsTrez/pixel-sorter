import os,sys,subprocess,time,numpy as np,cv2
sys.path.insert(0,'tools'); import grouping, layout
from multires import color_order
from pathlib import Path
B=os.path.expanduser('~/agent-workspaces/pixel-sorter-bench/'); O=Path(B+'local')
W,H=1280,800
layout.run('build/pixel-convert','--all-colors',O/'all.npy'); c=np.load(O/'all.npy').reshape(-1,4); os.remove(O/'all.npy')
c=c[color_order(c[:,:3])]; px=np.ascontiguousarray(c[np.linspace(0,len(c)-1,W*H).astype(int)]); del c
np.random.default_rng(1).shuffle(px)
np.save(O/'start.npy',layout.place(px.reshape(H,W,4),np.load(B+'night/chain3.npy'),0.1,1,W//10))
for tile,frac in ((0,1),(0,.4),(0,.2),(0,.1),(64,.2),(128,.2)):
    extra=['--cheat-tile-size',tile] if tile else []
    env=dict(os.environ,SHIFT_TILES='1') if tile else None
    src=O/'start.npy'; t=time.time()
    for seed,(k,per) in enumerate(((128,19670),(96,59010)),1):
        subprocess.run([str(a) for a in ('build/pixel-sorter-cuda',src,O/'s.npy','-k',k,'--passes',3,'--mirror-borders','--seed',seed,'-s',100000,'--cuda-swap-schedule',1,'--max-attempted-swaps',int(per*frac*W*H),*extra)],check=True,stdout=subprocess.DEVNULL,env=env); src=O/'s.npy'
    t=time.time()-t
    s=subprocess.run(['build/judge','--kernel-radius','96','--reference',str(O/'start.npy'),str(O/'s.npy')],capture_output=True,text=True,check=True).stdout.split(',')[1]
    layout.run('build/pixel-convert',O/'s.npy',O/('f%d_%d.png'%(tile,frac*10)))
    print('tile',tile or 'global','attempts x',frac,'score96',round(float(s),3),'seconds',round(t,1),'stray',round(grouping.measure(cv2.imread(str(O/('f%d_%d.png'%(tile,frac*10)))),12)[0],4),flush=True)
