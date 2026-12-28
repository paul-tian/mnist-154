from shape import *
import sys, concurrent.futures as cf,json
from blocks import fit_teacher
ds=np.load(sys.argv[1]);x=ds['x_train'];y=ds['y_train']
def test(spec):
    images=x[np.r_[0:20000,50000:60000]]
    F=hog(images,spec)
    F/=np.linalg.norm(F,axis=1,keepdims=True)
    W=fit_teacher(F[:20000],y[:20000],.03)
    return int(((F[20000:]@W).argmax(1)==y[50000:]).sum()),spec
rng=np.random.default_rng(912)
def draw():
    d,n=[(5,6),(5,8),(6,5),(6,6),(7,4)][rng.integers(5)]
    return (d,n,round(float(rng.uniform(14,21)/(d-1)),1),int(rng.integers(5,18)),int(rng.choice([2,3,4,6,8])),float(rng.choice([.5,.8,1,1.4])),int(rng.integers(25,52)),float(rng.choice([0,.3,.5,.7,1,-.5,-.8])),float(rng.choice([0,.25,.5])))
rows=[]
with cf.ThreadPoolExecutor(5) as pool:
    for stage in range(3):
        pop=[]
        for i in range(30):
            s=list(draw())
            if stage:
                par=rows[int(rng.integers(7))][1]
                for j in range(9):
                    if j<2 or rng.random()<.76:s[j]=par[j]
            pop.append(tuple(s))
        for h,s in pool.map(test,pop):
            print(h,*s,flush=True)
            rows.append((h,s))
        rows=sorted(set(rows),reverse=True)
