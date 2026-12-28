"""Nonlinear diagnostic. No test labels or images used."""
import sys,numpy as np,json
from scipy.linalg import cho_factor,cho_solve
from pathlib import Path
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def sub(x,d):
    # Order the original HOG coefficients by spatial frequency, then orientation.
    ii=np.arange(392)
    order=np.argsort(((ii%7+1)**2+(ii//7%7+1)**2)*400+ii)
    return norm(x[:,order[:d]])
def kernel_trial(f,y,d):
    f=sub(f,d).astype('d')
    nv=50000
    m=4096
    K=(f@f[:m].T)**5
    A=K[:nv].T@K[:nv]
    B=K[:nv].T@np.eye(10,dtype='f')[y[:nv]]
    rows=[]
    for size in (256,512,1024,2048,4096):
        w=cho_solve(cho_factor(A[:size,:size].astype('d')+.003*np.eye(size)),B[:size])
        val=int(((K[nv:,:size]@w).argmax(1)==y[nv:]).sum())
        print(d,size,val,flush=True)
        rows.append([d,size,val])
    return rows
if __name__=='__main__':
    scores=[]
    f=np.load('hog.npy');y=np.load(sys.argv[1])['y_train']
    for d in (32,46,64,80,96,128,160,192,256,392):
        scores.extend(kernel_trial(f,y,d))
    Path('kernel_val.json').write_text(json.dumps(scores))
