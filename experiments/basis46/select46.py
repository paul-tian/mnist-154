"""Build a column basis only from the 60k training examples."""
import numpy as np
import sys
d=np.load(sys.argv[1])
x=d["x"]
r=np.linalg.qr(x,mode='r')
keep=[]
for j in range(57):
    if np.linalg.matrix_rank(r[:,keep+[j]],tol=1e-7)>len(keep):
        keep.append(j)
drop=np.setdiff1d(np.arange(57),keep)
assert len(keep)==46 and np.array_equal(drop,np.r_[2,4,5:54:6])
basis=x[:,keep]
T=np.linalg.lstsq(basis,x,rcond=None)[0]
print("Dropped:",drop, "Train rank:",np.linalg.matrix_rank(basis))
print("Training max abs reconstruction error",np.max(abs(basis@T-x)))
np.savez('train46.npz',x=basis,y=d['y'],keep=keep,drop=drop,T=T)
