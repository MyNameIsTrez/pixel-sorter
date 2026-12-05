import os,sys,subprocess,time,numpy as np,cv2
sys.path.insert(0,'tools'); import grouping
B=os.path.expanduser('~/agent-workspaces/pixel-sorter-bench/'); O=B+'local/'
def sh(*a,**k): return subprocess.run([str(x) for x in a],check=True,capture_output=True,text=True,**k).stdout
sh('build/pixel-convert','--colors',512,512,O+'c.npy')
for seed in (1,2):
  for attempts in (2e9,20e9):
    for tile in (0,16,64,256):
        extra=['--cheat-tile-size',tile] if tile else []
        env=dict(os.environ,SHIFT_TILES='1') if tile else None
        t=time.time()
        sh('build/pixel-sorter-cuda',O+'c.npy',O+'o.npy','-k',16,'--seed',seed,'-s',100000,'--cuda-swap-schedule',1,'--max-attempted-swaps',int(attempts),*extra,env=env)
        t=time.time()-t
        s=sh('build/judge','--kernel-radius',16,'--reference',O+'c.npy',O+'o.npy').strip().split(',')[1]
        sh('build/pixel-convert',O+'o.npy',O+'t%d_%d_%d.png'%(tile,int(attempts/1e9),seed))
        print('seed',seed,'attempts %.0e'%attempts,'tile',tile or 'global','score',round(float(s),3),'seconds',round(t,1),flush=True)
