from pathlib import Path
import sys, time, json, concurrent.futures as cf
import blocks as b
import numpy as np
from family import extract, export
data=np.load(sys.argv[1])
x=data['x_train']
y=data['y_train'].astype('i')
engine=b.build_engine()
specs=[
 ('g','.7','fft',4,4,99),
 ('q','.7','.11',5,5,72),
 ('h','1','.11',5,5,71),
 ('m','.7','.11',5,5,57),
 ('z','.7','.11',5,5,46),
 ('q','.7','fft',5,5,90),
 ('c','.7','.11',5,5,70)]
def run(spec,number,pool,steps=12,n=50000):
 start=time.time()
 F=extract(x,spec)
 b.D=F.shape[1]
 rank=np.linalg.matrix_rank(F[:n])
 assert b.D>=22
 t=b.Dataset(F[:n],y[:n],.083)
 op=b.Search(t)
 def init(i):
    rng=np.random.default_rng(19557+i)
    cfg=[(.65,.06,.06),(.85,.1,.018),(.85,.25,.03)][i%3]
    scale=t.teacher.std()*rng.uniform(1.55,2.4)
    return b.anneal(engine,t,op.C,*cfg,scale,i+1001,1500,2)
 pop=np.vstack(list(pool.map(init,range(24))))
 pop=sorted(pop,key=lambda q:b.smooth_loss(t,op.C[q]))[:8]
 for i in range(steps):
    def refine(j):
        cs=b.adapt(engine,op,pop[j],779971+i*100+j,prog=i/steps)
        qs=np.vstack((pop[j],cs))
        return qs[op.loss(qs).argmin()].copy()
    pop=list(pool.map(refine,range(8)))
    pop=sorted(pop,key=lambda q:op.loss([q])[0])
    if i%5==4:pop=pop[:6]+pop[:2]
 w=pop[0]
 key=op.encode(w)
 W=np.frombuffer(key,dtype='u1').astype('int64')**np.arange(11,21)[:,None]
 pred=(F@W.T).argmin(1)
 src=export(spec,key)
 if n==60000: assert len(src)<=200
 if n==60000:
    Path(str(number)+'.py').write_bytes(src)
    out={'spec':spec,'rank':int(rank),'zeros':key.count(b'@'),'train':int((pred==y).sum()),'bytes':len(src),'key':key.decode()}
    Path(str(number)+'.json').write_text(json.dumps(out,indent=2))
    print(number, out,flush=True)
    return
 row=dict(spec=spec, key=key.decode(),length=len(src),rank=int(rank),train=int((pred[:n]==y[:n]).sum()),validation=int((pred[n:]==y[n:]).sum()),float_val=int(((F[n:]@t.teacher).argmax(1)==y[n:]).sum()),zeros=key.count(b'@'))
 print(number,round(time.time()-start,1),row,flush=True)
 Path(f'{number}.json').write_text(json.dumps(row))
if __name__=='__main__':
 with cf.ThreadPoolExecutor(8) as pool:
    for i,s in enumerate(specs):run(s,i,pool)
