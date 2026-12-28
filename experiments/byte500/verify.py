import numpy as np,sys,hashlib,json
from pathlib import Path
from shape import hog
from prepare import SHA
specs=[(5,6,4,9,6,.7,36,.35,0),(4,6,5,14,6,.7,36,.4,.25),(5,8,4,9,6,.7,36,.35,0),(4,8,5,12,6,.7,36,.35,0)]
def verify(path,x,y):
    raw=path.read_bytes()
    assert all(32<=b<=126 for b in raw)
    code=compile(raw,str(path),'exec')
    def one(im):
        env={'X':im}
        exec(code,env)
        return int(env['p'])
    pred=np.array([one(im) for im in x])
    if path.stem.startswith('net'):
        i,h,l=map(int,path.stem[3:].split('_'))
        f=hog(x,specs[i])
        q=np.load(path.with_suffix('.npy'))
        direct=(np.maximum(0,(f-f.mean(1,keepdims=True))@q[:-10*h].reshape(-1,h))@q[-10*h:].reshape(-1,10)).argmax(1)
    else:
        r=json.loads(path.with_suffix('.json').read_text())
        f=hog(x,r['spec'])
        w=np.frombuffer(r['key'].encode(),'u1').astype('i8')**np.arange(11,21)[:,None]
        direct=(f@w.T).argmin(1)
    assert np.array_equal(pred,direct),(path,(pred!=direct).sum())
    print(path.name,len(raw),f.shape[1],(pred==y).sum(),hashlib.sha256(raw).hexdigest(),flush=True)
if __name__=='__main__':
    assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()==SHA
    ar=np.load(sys.argv[1])
    for name in sorted(sys.argv[2:]):verify(Path(name),ar['x_test'],ar['y_test'])
