from pathlib import Path
import numpy as np,sys,hashlib,json,time
def run(path,x):
    src=Path(path).read_bytes()
    assert len(src)<=10240 and all(32<=v<=126 for v in src)
    code=compile(src,path,'exec')
    result=[]
    for im in x:
        env={'X':im}
        exec(code,env)
        result.append(int(env["p"]));env.clear()
    return np.array(result)
if __name__=='__main__':
    data,split,name,chunk=sys.argv[1:]
    raw=Path(data)
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==__import__('prepare').SHA
    a=np.load(data)
    x=a['x_'+split][-10000:]
    x.flags.writeable=False
    i=int(chunk)
    pred=run(name,x[i*1000:(i+1)*1000])
    np.save(name+'.'+chunk,pred)
