from blocks import *
import time
import concurrent.futures as cf
import sys

def train(x,y,trial):
    start=time.time()
    engine=build_engine()
    t=Dataset(x,y.astype("i"),reg=.083)
    op=Search(t)
    def score(q):
        return ((t.X @ op.C[q]).argmax(1)==y).mean()
    def init(i):
        rng=np.random.default_rng(19557+i+trial*10000)
        cfg=[(.65,.06,.06),(.85,.1,.018),(.85,.25,.03)][i%3]
        scale=t.teacher.std()*rng.uniform(1.55,2.4)
        return anneal(engine,t,op.C,*cfg,scale,i+1001+trial*10000,2400,3)
    def report(label,qs):
        acc=[round(100*float(score(q)),4) for q in qs]
        print(label,round(time.time()-start,1),acc,flush=True)
        np.save("current.npy",np.stack(qs))
    with cf.ThreadPoolExecutor(8) as pool:
        pop=np.vstack(list(pool.map(init,range(40))))
        pop=sorted(pop,key=lambda q:smooth_loss(t,op.C[q]))[:8]
        report("init",pop)
        for i in range(40):
            def refine(j):
                candidates=adapt(engine,op,pop[j],779971+trial*10000+i*100+j,prog=i/40)
                qs=np.vstack((pop[j],candidates))
                return qs[op.loss(qs).argmin()].copy()
            pop=list(pool.map(refine,range(8)))
            pop=sorted(pop,key=lambda q:op.loss([q])[0])
            report(i,pop)
            if (i+1)%10==0:pop=pop[:6]+pop[:2]
    return float(op.loss([pop[0]])[0]),op.encode(pop[0])

if __name__=="__main__":
    data=np.load(sys.argv[1])
    trials=[]
    for trial in range(4):
        loss,key=train(data['x'],data['y'],trial)
        print('trial',trial,loss,key,flush=True)
        Path(f'trial{trial}.bin').write_bytes(key)
        trials.append((loss,key))
    loss,key=min(trials)
    print("Selected by training margin loss:",loss,key)
    Path("key.bin").write_bytes(key)
