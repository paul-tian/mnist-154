"""Out-of-budget comparison, 46 low-dimensional versus validation winner.
Allow extra storage for a nonlinear head. Training payload sizes exclude Python.
"""
import json,sys
from pathlib import Path
import numpy as np
from nonlinear import hog,fit
from kernel_race import sub
if __name__=='__main__':
    ar=np.load(sys.argv[1])
    y=ar['y_train']
    f=np.load('hog.npy')
    rows=json.loads(Path('kernel_val.json').read_text())
    targets=[]
    for group in (rows,[r for r in rows if r[0]<=46],[r for r in rows if r[1]<=1024]):
        d,m,val=max(group,key=lambda z:(z[2],-z[0]*z[1]))
        print('frozen choice',d,m,val,flush=True)
        X=sub(f,d)
        z,w=fit(X,y,m)
        z=z.astype('f')
        w=w.astype('f')
        targets.append((d,m,val,z,w))
    ft=hog(ar['x_test'])
    results=[]
    for d,m,val,z,w in targets:
        out=(sub(ft,d)@z.T)**5@w
        acc=int((out.argmax(1)==ar['y_test']).sum())
        results.append(dict(features=d,landmarks=m,validation=val,test=acc,weights_bytes=int(z.nbytes+w.nbytes)))
        print(results[-1],flush=True)
    Path('large_results.json').write_text(json.dumps(results,indent=2))
