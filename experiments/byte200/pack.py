"""Small nonlinear controls. All learned bytes including landmarks are charged."""
from nonlinear import hog
from kernel_race import sub
import numpy as np
from scipy.linalg import cho_solve,cho_factor
from pathlib import Path
import sys,json
def pack(f,y,m,power,nbits,regularizer,n):
    # Rounding to a shared grid avoids storing scale factors. Refit after rounding.
    top=(2**(nbits-1)-1)
    centers=np.clip(np.rint(f[:m]*(top/.46)),-top,top).astype(np.int8)
    z=centers.astype(float)*(.46/top)
    a=(f[:n]@z.T)**power
    W=cho_solve(cho_factor(a.T@a+regularizer*np.eye(m)),a.T@np.eye(10)[y[:n]])
    head=np.rint(W*127/np.max(abs(W))).astype(np.int8)
    if nbits==4:
        u=centers.ravel().astype(int)+8
        centers=(16*u[::2]+u[1::2]).astype(np.uint8)
    return centers.tobytes()+head.tobytes()
def infer(f,raw,d,m,power,nbits):
    c=np.frombuffer(raw[:-10*m],np.int8)
    if nbits==4:
        a=c.view(np.uint8)
        c=np.stack([a//16,a%16],axis=-1).astype(np.int8)-8
    head=np.frombuffer(raw[-10*m:],np.int8).reshape(m,10)
    return ((f@c.reshape(m,d).T)**power@head).argmax(1)
if __name__=='__main__':
    ar=np.load(sys.argv[1]);y=ar['y_train']
    x=np.load('hog.npy'); rows=[]
    # Predeclared budgets. Choose power on the last 10,000 training rows.
    for d,m,bits in [(46,1024,4),(64,1024,4),(96,1024,4),(128,1024,4),(128,1024,8),(160,2048,8)]:
        f=sub(x,d)
        tests=[]
        for power in (4,6,8):
            blob=pack(f,y,m,power,bits,.003,50000)
            hits=int((infer(f[50000:],blob,d,m,power,bits)==y[50000:]).sum())
            tests.append((hits,power))
        hits,power=max(tests)
        print(d,m,bits,tests,flush=True)
        rows.append(dict(d=d,m=m,power=power,nbits=bits,validation=hits,bytes=len(blob)))
    # Precommit a lower-cost candidate and a higher accuracy one.
    picks=[min([r for r in rows if r['validation']>=9900] or rows,key=lambda r:(r['bytes'],-r['validation'])),max(rows,key=lambda r:r['validation'])]
    ft=hog(ar['x_test'])
    for i,row in enumerate(picks):
        d,m,power,bits=[row[k] for k in ['d','m','power','nbits']]
        blob=pack(sub(x,d),y,m,power,bits,.003,60000)
        Path(f'packed{i}.bin').write_bytes(blob)
        row['test']=int((infer(sub(ft,d),blob,d,m,power,bits)==ar['y_test']).sum())
        row['file']=f'packed{i}.bin'
        print(row,flush=True)
    Path('packed_results.json').write_text(json.dumps(rows,indent=2))
