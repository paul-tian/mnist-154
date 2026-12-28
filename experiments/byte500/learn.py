import blocks as b
from feat import *
import time,sys,json
from pathlib import Path
import concurrent.futures as cf
def learn(F,y,seed=0,rounds=14,n=50000):
    rng=np.random.default_rng(seed)
    D=b.D=F.shape[1]
    t=b.Dataset(F[:n],y[:n].astype('i'),.06)
    engine=b.build_engine()
    op=b.Search(t)
    def init(i):
        rng=np.random.default_rng(19557+i+seed)
        cfg=[(.65,.06,.06),(.85,.1,.018),(.85,.25,.03)][i%3]
        return b.anneal(engine,t,op.C,*cfg,t.teacher.std()*rng.uniform(1.5,2.4),i+1001+seed,950,2)
    with cf.ThreadPoolExecutor(8) as pool:
        pop=np.vstack(list(pool.map(init,range(12))))
        pop=sorted(pop,key=lambda q:b.smooth_loss(t,op.C[q]))[:8]
        for i in range(rounds):
            def refine(j):
                cs=b.adapt(engine,op,pop[j],779971+i*100+j+seed,prog=i/rounds)
                qs=np.vstack((pop[j],cs))
                return qs[op.loss(qs).argmin()].copy()
            pop=list(pool.map(refine,range(8)))
            pop=sorted(pop,key=lambda q:op.loss([q])[0])
            if i%5==4:pop=pop[:6]+pop[:2]
    w=pop[0]
    key=op.encode(w)
    pred=(F@op.C[w]).argmax(1)
    return dict(key=key.decode(),train=int((pred[:n]==y[:n]).sum()),valid=int((pred[n:]==y[n:]).sum()),teacher=int(((F[n:]@t.teacher).argmax(1)==y[n:]).sum()),rank=int(np.linalg.matrix_rank(F[:n])))
def short(spec):
    s=expr(spec).replace('int(38*X.sum())','(38*X.sum().item())')
    if spec[1]==8:s=s.replace('c_[:8][:,:,None]*pi*2/8','c_[:8,None]*pi/4').replace('c_[:8,None]', 'c_[:8][:,:,None]')
    s=s.replace('X=X*1.;X=X[2:]+2*X[1:-1]+X[:-2];X=X[:,2:]+2*X[:,1:-1]+X[:,:-2];','X=X*1.;X=X[2:]+2*X[1:-1]+X[:-2];X=X[:,2:]+2*X[:,1:-1]+X[:,:-2];')
    return s.replace('**0.','**.').replace('X.sum().item()','int(X.sum())').replace('(38*int(X.sum()))','int(38*X.sum())')
def export(spec,key):
    return short(spec)+'p=argmin([*b"'+key+'"]**c_[11:21]@f.ravel())'
if __name__=='__main__':
    ds=np.load(sys.argv[1])
    for i,s in enumerate([(5,8,9,4,1,0,38,.5),(5,6,12,4,1,1,38,.5),(5,8,9,4,3,1,38,.5)]):
        F=feat(ds['x_train'],s)
        r=learn(F,ds['y_train'])
        src=export(s,r['key'])
        r.update(spec=s,length=len(src))
        print(r,flush=True)
        Path(f'base{i}.json').write_text(json.dumps(r))
