import numpy as np,sys,time
from pathlib import Path
def test(name,x,y):
    raw=Path(name).read_bytes()
    assert len(raw)<5000 and all(32<=i<=126 for i in raw)
    # Precompile the fixed loop strings once for speed.
    from functools import lru_cache
    cache=lru_cache(None)(lambda s:compile(s,'loop','exec'))
    code=compile(raw,name,'exec')
    def predict(im):
        env={'X':im}
        env['exec']=lambda s:exec(cache(s),env)
        exec(code,env)
        p=int(env['p'])
        env.clear()
        return p
    stamp=time.time()
    p=np.array([predict(im) for im in x])
    print(name,len(raw),int((p==y).sum()),len(x),round(time.time()-stamp,1),flush=True)
if __name__=='__main__':
    a=np.load(sys.argv[1]);split=sys.argv[2]
    x,y=a['x_'+split][-10000:],a['y_'+split][-10000:]
    for f in sys.argv[3:]:test(f,x,y)
