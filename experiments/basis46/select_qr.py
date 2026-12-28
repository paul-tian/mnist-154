import numpy as np
import scipy.linalg as la
import sys
d=np.load(sys.argv[1])
x=d['x']
r=np.linalg.qr(x,mode='r')
keep=np.sort(la.qr(r,pivoting=True)[2][:46])
assert np.linalg.matrix_rank(r[:,keep])==46
T=np.linalg.lstsq(x[:,keep],x,rcond=None)[0]
drop=np.setdiff1d(np.arange(57),keep)
print(drop,np.max(abs(x[:,keep]@T-x)))
np.savez('train46.npz', x=x[:,keep],y=d['y'],keep=keep,drop=drop,T=T)
