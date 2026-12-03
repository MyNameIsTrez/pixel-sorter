import sys, numpy as np, subprocess
a=np.fromfile(sys.argv[1],np.uint16).reshape(512,512,4); np.save(sys.argv[2]+'.npy',a)
subprocess.run(['/home/trez/Programming/pixel-sorter/build/pixel-convert',sys.argv[2]+'.npy',sys.argv[2]+'.png'],check=True)
i=np.fromfile('in.raw',np.uint64); assert np.array_equal(np.sort(i),np.sort(a.reshape(-1,4).view(np.uint64).ravel())), 'pixels changed'
