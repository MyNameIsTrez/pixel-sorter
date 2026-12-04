# which edge measure of the shown tile best predicts where the owner drew?
import sys,numpy as np,base64,cv2,itertools
sys.path.insert(0,'tools'); sys.dont_write_bytecode=True
import vision_test as vt
L=vt.cut_lines('/home/trez/agent-workspaces/pixel-sorter-bench/proto/box_climb11_1320e9.png')
b=open('results/vision/2026-12-04_draw.txt').read().split('\n\n')
log=[l.split(',') for l in b[1].strip().split('\n')[1:]]; st=[l.split(',') for l in b[2].strip().split('\n')[1:]]
T=380
un=lambda s:np.frombuffer(base64.b64decode(s),'<i2').reshape(232,232,3).astype(np.float64)/20000
M1=np.array([[0.4122214708,0.5363325363,0.0514459929],[0.2119034982,0.6806995451,0.1073969566],[0.0883024619,0.2817188376,0.6299787005]])
M2=np.array([[0.2104542553,0.7936177850,-0.0040720468],[1.9779984951,-2.4285922050,0.4505937099],[0.0259040371,0.7827717662,-0.8086757660]])
XYZ=np.array([[0.4124,0.3576,0.1805],[0.2126,0.7152,0.0722],[0.0193,0.1192,0.9505]])
def spaces(ok):
    lin=np.clip((ok@np.linalg.inv(M2).T)**3@np.linalg.inv(M1).T,0,1)
    xyz=lin@XYZ.T/[0.9505,1,1.089]
    f=np.where(xyz>0.008856,np.cbrt(xyz),7.787*xyz+16/116)
    lab=np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],-1)/100
    bt2020=lin@np.array([[0.6274,0.3293,0.0433],[0.0691,0.9195,0.0114],[0.0164,0.0880,0.8956]]).T
    lms=bt2020@(np.array([[1688,2146,262],[683,2951,462],[99,309,3688]])/4096).T
    y=(np.clip(lms,0,1)*120/10000)**(2610/16384); pq=((3424/4096+2413/128*y)/(1+2392/128*y))**(2523/32)
    ict=pq@(np.array([[2048,2048,0],[6610,-13613,7003],[17933,-17390,-543]])/4096).T
    cone=np.log(lms+0.01)
    lum,rg,by=cone[...,0]*0.7+cone[...,1]*0.3, cone[...,0]-cone[...,1], cone[...,2]-(cone[...,0]+cone[...,1])/2
    return {'oklab':ok,'cielab':lab,'ictcp':ict,'logcone':np.stack([lum,rg,by],-1),'srgb':np.where(lin<=0.0031308,12.92*lin,1.055*lin**(1/2.4)-0.055)}
# squares: shown image in unturned crop coordinates and a mask of the strokes, both over the visible window
squares=[]
for r in log:
    rnd,n,tile,d=int(r[0]),r[1],int(r[2]),float(r[3]); tx,ty,ox,oy,turn=int(r[6]),int(r[7]),float(r[8]),float(r[9]),int(r[10])
    mask=np.zeros((232,232),np.uint8)
    for s in st:
        if int(s[0])==rnd and int(s[1])==tile:
            q=np.array([p.split() for p in s[4].split(';')],float)-[tx,ty]
            q=q[(q.min(1)>1)&(q.max(1)<T-2)]
            if len(q)<3: continue
            if turn&1: q[:,0]=T-q[:,0]
            if turn&2: q[:,1]=T-q[:,1]
            if turn&4: q=q[:,::-1]
            cv2.polylines(mask,[np.round(q/2+[ox,oy]).astype(np.int32)],False,1,1)
    near=cv2.distanceTransform(1-mask,cv2.DIST_L2,3)<=6
    y,x=np.mgrid[0:232,0:232]; inner=(x>=ox+12)&(x<ox+178)&(y>=oy+12)&(y<oy+178)
    if mask[inner].sum()==0: continue
    squares.append((n,d,near,inner))
print('squares with strokes',len(squares))
base={n:un(L[n]['base']) for n in L}; line={n:un(L[n]['line']) for n in L}
cache={}
for i,(n,d,_,_) in enumerate(squares): cache.setdefault((n,d),spaces(base[n]+d*line[n]))
def edge(img,op,sig,wc,mask_w):
    im=cv2.GaussianBlur(img,(0,0),sig)*[1,wc,wc]
    if op=='slope':
        gx=cv2.Sobel(im,cv2.CV_64F,1,0,ksize=3); gy=cv2.Sobel(im,cv2.CV_64F,0,1,ksize=3)
        e=np.sqrt((gx**2+gy**2).sum(-1))
    else:
        xx=cv2.Sobel(im,cv2.CV_64F,2,0,ksize=3); yy=cv2.Sobel(im,cv2.CV_64F,0,2,ksize=3); xy=cv2.Sobel(im,cv2.CV_64F,1,1,ksize=3)
        e=np.sqrt((xx**2+yy**2+2*xy**2).sum(-1))
    if mask_w: e=e/(cv2.GaussianBlur(e,(0,0),24)+mask_w*e.mean()+1e-12)   # divide by the busyness around
    return e
def auc(score,pos):
    order=np.argsort(score,kind='stable'); rank=np.empty(len(score)); rank[order]=np.arange(len(score))
    p=pos.sum(); return (rank[pos].sum()-p*(p-1)/2)/(p*(len(score)-p))
res=[]
for sp,op,sig,wc,mw in itertools.product(['oklab','cielab','ictcp','logcone','srgb'],['slope','bend'],[3,6,10],[0.5,1,2],[0,0.5]):
    maps={}
    per={n:[] for n in L}
    for n,d,near,inner in squares:
        if (n,d) not in maps: maps[(n,d)]=edge(cache[(n,d)][sp],op,sig,wc,mw)
        per[n].append(auc(maps[(n,d)][inner],near[inner]))
    res.append((np.mean([np.mean(v) for v in per.values()]),sp,op,sig,wc,mw,[np.mean(v) for v in per.values()]))
res.sort(reverse=True)
for r in res[:8]: print(f'{r[0]:.3f}',r[1:6],np.round(r[6],3))
print('best per space and operator')
seen=set()
for r in res:
    if (r[1],r[2]) not in seen: seen.add((r[1],r[2])); print(f'  {r[0]:.3f}',r[1:6],np.round(r[6],3))
print('leave one region out (choose on two, test on third):')
names=list(L)
for k in range(3):
    best=max(res,key=lambda r:sum(r[6])-r[6][k]); print(' ',names[k],f'{best[6][k]:.3f}',best[1:6])
# ceiling: predict a square from the other squares of the same region and the same ridge presence
per={n:[] for n in L}
for i,(n,d,near,inner) in enumerate(squares):
    other=sum((s[2]&s[3]).astype(float)/1 for j,s in enumerate(squares) if j!=i and s[0]==n and (s[1]>0)==(d>0))
    cover=sum(s[3].astype(float) for j,s in enumerate(squares) if j!=i and s[0]==n and (s[1]>0)==(d>0))
    h=cv2.GaussianBlur(other/np.maximum(cover,1),(0,0),3)
    per[n].append(auc(h[inner],near[inner]))
print('ceiling (other squares of his)',f'{np.mean([np.mean(v) for v in per.values()]):.3f}',np.round([np.mean(v) for v in per.values()],3))

# --- variant: w.py (runs with everything above its 'res=[]' line) ---
# src=open('/tmp/claude-1000/s/489597098057/scratchpad/edges_fit.py').read().split("\nres=[]")[0]
# exec(src)
# W=[0,0.25,0.5,1,2]
# for sp in ('oklab','ictcp','cielab'):
#     res=[]
#     for w in itertools.product(W,W,W):
#         if max(w)==0: continue
#         per={n:[] for n in L}; maps={}
#         for n,d,near,inner in squares:
#             if (n,d) not in maps: maps[(n,d)]=edge(cache[(n,d)][sp]*w,'slope',4,1,0)
#             per[n].append(auc(maps[(n,d)][inner],near[inner]))
#         v=[np.mean(x) for x in per.values()]; res.append((np.mean(v),w,v))
#     res.sort(reverse=True)
#     equal=[r for r in res if r[1]==(1,1,1)][0]
#     loo=[max(res,key=lambda r:sum(r[2])-r[2][k])[2][k] for k in range(3)]
#     print(sp,'equal weights',f'{equal[0]:.3f}','best',f'{res[0][0]:.3f}',res[0][1],'leave one region out',np.round(loo,3),f'{np.mean(loo):.3f}')

# --- variant: sub.py (runs with everything above its 'res=[]' line) ---
# src=open('/tmp/claude-1000/s/489597098057/scratchpad/edges_fit.py').read().split("\nres=[]")[0]
# exec(src)
# for sp in ('oklab','ictcp','cielab','srgb','logcone'):
#     res=[]
#     for wl,sig,s2 in itertools.product((0.25,0.5,1,2),(3,6),(8,16,32)):
#         per={n:[] for n in L}; maps={}
#         for n,d,near,inner in squares:
#             if (n,d) not in maps:
#                 e=edge(cache[(n,d)][sp]*([wl,1,1] if sp!='srgb' else [1,1,1]),'slope',sig,1,0)
#                 maps[(n,d)]=e-cv2.GaussianBlur(e,(0,0),s2)   # slope above that of the surroundings
#             per[n].append(auc(maps[(n,d)][inner],near[inner]))
#         v=[np.mean(x) for x in per.values()]; res.append((np.mean(v),(wl,sig,s2),v))
#     res.sort(reverse=True)
#     loo=[max(res,key=lambda r:sum(r[2])-r[2][k])[2][k] for k in range(3)]
#     print(sp,'best',f'{res[0][0]:.3f}',res[0][1],'| equal weights best',f'{max(r[0] for r in res if r[1][0]==1):.3f}','| leave one region out',np.round(loo,3),f'{np.mean(loo):.3f}')
