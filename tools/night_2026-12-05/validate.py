import sys,os,cv2,numpy as np; sys.path.insert(0,'tools'); import grouping
B=os.path.expanduser('~/agent-workspaces/pixel-sorter-bench/')
def labels(im,k=12):
    small=cv2.resize(im,(160,100),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    lab=cv2.cvtColor(cv2.GaussianBlur(small,(0,0),1),cv2.COLOR_BGR2Lab)
    grid=(np.mgrid[0:24,0:24,0:24].reshape(3,-1).T[:,None]/23).astype(np.float32)
    col=cv2.cvtColor(grid,cv2.COLOR_BGR2Lab).reshape(-1,3); cv2.setRNGSeed(1)
    c=cv2.kmeans(col,k,None,(3,50,.1),3,cv2.KMEANS_PP_CENTERS)[2]
    return np.argmin(((lab[...,None,:]-c)**2).sum(-1),-1)
def border(im):
    return float(np.mean([((l[1:]!=l[:-1]).sum()+(l[:,1:]!=l[:,:-1]).sum())/l.size for l in (labels(im,k) for k in (8,12,18))]))
def bends(im):
    lab=cv2.GaussianBlur(cv2.cvtColor(cv2.resize(im,(320,200),interpolation=cv2.INTER_AREA).astype(np.float32)/255,cv2.COLOR_BGR2Lab),(0,0),3)
    d=lambda x,y:cv2.Sobel(lab,cv2.CV_32F,x,y,ksize=3)
    xx,yy,xy=d(2,0),d(0,2),d(1,1); return np.sqrt(((np.abs((xx+yy)/2)+np.sqrt(((xx-yy)/2)**2+xy**2))**2).sum(2))
measures={'border':border,'bend_mean':lambda i:float(bends(i).mean()),'bend_p90':lambda i:float(np.percentile(bends(i),90)),
 'bend_p99':lambda i:float(np.percentile(bends(i),99)),'stray24':lambda i:grouping.measure(i,24)[0]}
if __name__=='__main__':
    won=dict(zip(range(34,43),'AAABBBABB'))
    for name,f in measures.items():
        out=[]
        for n,w in won.items():
            v={l:f(cv2.imread(B+'blind%d/%s.png'%(n,l))) for l in 'AB'}; out.append(min(v,key=v.get)==w)
        print(name,sum(out),'of 9',''.join('+' if o else '-' for o in out),flush=True)
    # traces of blind 41: bend strength along the owner's lines against the whole image
    for s in 'AB':
        b=bends(cv2.imread(B+'blind41/%s.png'%s)); on=[]
        for line in open(B+'blind41/traces2.txt'):
            p=line.strip().split(',')
            if p[0]==s:
                for q in p[2].split(';'):
                    x,y=(float(v)*320/1024 for v in q.split()); on.append(b[max(0,int(y)-3):int(y)+4,max(0,int(x)-3):int(x)+4].max())
        print('traced',s,'median percentile of strongest bend nearby',round(float(np.mean(b[...,None].ravel()<np.median(on)))*100))
