"""Quantisation-aware training of a compact HOG + MLP comparison."""
import numpy as np,json,sys
from nonlinear import hog
from kernel_race import sub
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def quant(w,k):
    scale=np.sqrt(np.mean(w*w))*(1 if k==1 else .55)
    q=np.clip(np.rint(w/scale),-k,k)
    return q*scale,q

def train(x,y,d,h,k,n):
    rng=np.random.default_rng(925)
    X=sub(x[:n],d).astype('f')
    # A DC feature is substituted for explicit biases by concatenating ones.
    X=np.column_stack((X,np.ones(n,'f')*.25))*8
    Y=np.eye(10,dtype='f')[y[:n]]
    A=rng.normal(0,.09,(d+1,h)).astype('f')
    B=rng.normal(0,.14,(h,10)).astype('f')
    params=[A,B]
    m=[np.zeros_like(w) for w in params]
    v=[np.zeros_like(w) for w in params]
    for ep in range(64):
        alpha=np.clip((ep-12)/18,0,1)
        lr=.003*(1+np.cos(np.pi*ep/64))+.0001
        ids=rng.permutation(n)
        for i in range(0,n,512):
            ix=ids[i:i+512]
            f=X[ix]
            a,b=[w*(1-alpha)+alpha*quant(w,k)[0] for w in params]
            mid=np.maximum(f@a,0)
            z=mid@b
            z=np.exp(z-z.max(1,keepdims=True))
            grad=(z/z.sum(1,keepdims=True)-Y[ix])/len(ix)
            for j,g in enumerate((f.T@((grad@b.T)*(mid>0)),mid.T@grad)):
                m[j]*=.9;m[j]+=.1*g
                v[j]*=.999;v[j]+=.001*g*g
                params[j]-=lr*(m[j]/(np.sqrt(v[j])+1e-8)+.02*params[j])
    q=np.concatenate([quant(w,k)[1].ravel() for w in params]).astype(int)+k
    group=4 if k==1 else 2
    data=q.reshape(-1,group)@((2*k+1)**np.arange(group))
    return (data+35).astype('uint8').tobytes()
def infer(x,d,h,k,key):
    a=np.frombuffer(key,np.uint8).astype(int)-35
    r=np.arange(4 if k==1 else 2)
    q=(a[:,None]//(2*k+1)**r%(2*k+1)-k).ravel()
    return (np.maximum(np.column_stack((sub(x,d),np.full(len(x),.25)))@q[:-10*h].reshape(-1,h),0)@q[-10*h:].reshape(h,10)).argmax(1)
if __name__=='__main__':
    ar=np.load(sys.argv[1]); x=np.load("hog.npy"); y=ar["y_train"]
    def fit(p):
        d,h,k=p
        key=train(x,y,d,h,k,50000)
        hits=int((infer(x[50000:],d,h,k,key)==y[50000:]).sum())
        print(d,h,k,hits,len(key),flush=True)
        return [d,h,k,hits,len(key)]
    with ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(fit,[(64,32,4),(80,32,4),(96,40,4),(96,48,4),(128,64,4),(96,48,1),(128,64,1),(160,96,1)]))
    chosen=[max(rows,key=lambda r:(r[3],-r[4])),min([r for r in rows if r[3]>=9910] or rows,key=lambda r:r[4])]
    test=hog(ar['x_test'])
    for row in chosen:
        if len(row)>5:continue
        d,h,k=row[:3]
        key=train(x,y,d,h,k,60000)
        name=f'low{d}_{h}_{k}.bin'
        Path(name).write_bytes(key)
        pred=infer(test,d,h,k,key)
        row.extend([int((pred==ar['y_test']).sum()),name])
        print(row,flush=True)
    Path('low_scores.json').write_text(json.dumps(rows))
