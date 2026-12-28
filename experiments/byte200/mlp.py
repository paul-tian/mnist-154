"""Learn a small 8-bit nonlinear head on the HOG control."""
import numpy as np,sys,json
from pathlib import Path
from kernel_race import sub
from nonlinear import hog
from concurrent.futures import ThreadPoolExecutor

def optimize(x,y,n,d,h,seed,epochs):
    rng=np.random.default_rng(seed)
    f=sub(x[:n],d).astype('f')
    t=np.eye(10,dtype='f')[y[:n]]
    u=f.mean(0)
    X=np.ascontiguousarray((f-u)*15)
    W=rng.normal(0,1/np.sqrt(d),(d,h)).astype('f')
    V=rng.normal(0,1/np.sqrt(h),(h,10)).astype('f')
    b=np.zeros(h,'f')
    theta=[W,V,b]
    m=[np.zeros_like(v) for v in theta]
    r=[np.zeros_like(v) for v in theta]
    for ep in range(epochs):
        rate=.0025*(1+np.cos(np.pi*ep/epochs))+.00015
        ids=rng.permutation(n)
        for i in range(0,n,384):
            ix=ids[i:i+384]
            a=X[ix]
            z=a@W+b
            act=np.maximum(z,0)
            logits=act@V
            p=np.exp(logits-logits.max(1,keepdims=True))
            err=(p/p.sum(1,keepdims=True)-t[ix])/len(ix)
            delta=(err@V.T)*(z>0)
            for k,g in enumerate((a.T@delta,act.T@err,delta.sum(0))):
                m[k]*=.9;m[k]+=.1*g
                r[k]*=.999;r[k]+=.001*g*g
                theta[k]-=rate*(m[k]/(np.sqrt(r[k])+1e-7)+.015*theta[k])
    A=np.vstack([15*W,b-15*u@W])
    weights=[np.rint(127*a/np.abs(a).max()).astype('i1') for a in (A,V)]
    return b''.join(w.tobytes() for w in weights)

def apply(x,d,h,blob):
    W=np.frombuffer(blob,'i1').astype(float)
    X=np.column_stack((sub(x,d),np.ones(len(x))))
    return (np.maximum(X@W[:-10*h].reshape(-1,h),0)@W[-10*h:].reshape(h,10)).argmax(1)

if __name__=='__main__':
    ds=np.load(sys.argv[1]); f=np.load('hog.npy');y=ds['y_train']
    settings=[(46,32),(64,32),(80,48),(96,48),(128,64),(160,96),(192,128),(256,192)]
    def check(dh):
        d,h=dh
        blob=optimize(f,y,50000,d,h,907,36)
        hits=int((apply(f[50000:],d,h,blob)==y[50000:]).sum())
        print(d,h,len(blob),hits,flush=True)
        return [hits,len(blob),d,h]
    with ThreadPoolExecutor(4) as p:
        rows=list(p.map(check,settings))
    candidates=[max(rows,key=lambda r:(r[0],-r[1])),min([r for r in rows if r[0]>=9900] or rows,key=lambda r:r[1])]
    results=[]
    for hits,size,d,h in candidates:
        if results and d==results[0]['d']:continue
        blob=optimize(f,y,60000,d,h,907,36)
        Path(f'net{d}.bin').write_bytes(blob)
        results.append(dict(validation=hits,d=d,h=h,size=len(blob)))
    test=hog(ds['x_test'])
    for row in results:
        d=row['d']
        pred=apply(test,d,row['h'],Path(f'net{d}.bin').read_bytes())
        row['test']=int((pred==ds['y_test']).sum())
        print(row,flush=True)
    Path('mlp_scores.json').write_text(json.dumps(dict(validation=rows,models=results),indent=2))
