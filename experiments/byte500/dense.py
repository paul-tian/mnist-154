from pathlib import Path
import numpy as np
for path in Path('.').glob('net*_0.npy'):
    i,h,l=map(int,path.stem[3:].split('_'))
    q=np.load(path.with_suffix('.npy'))
    r=np.r_[q[:-10*h],q[-10*h:].reshape(h,10).T.ravel()]
    n=len(r)
    a=np.pad((r+1)//2,(0,-n%13)).reshape(-1,13)@2**np.arange(13)
    key=(np.stack((a%91,a//91),1)+35).astype('u1').tobytes().decode()
    assert not key.endswith(chr(92))
    from export import code
    from verify import specs
    src=code(specs[i],"").split("p=argmin")[0].replace("i*(i.T@X@i)/(36*X.sum())","i*i.T@X@i/X.sum()/36").replace(";u,v=",";z%=1;u,v=").replace("1-z%1","1-z").replace("*(z%1)","*z").replace("maximum","fmax").replace("][:,:,None]","][:,None]").replace("f=s@","f=(s@").replace(";f=f**",")**").rstrip(";")+f";w=;p=argmax(w[-10:]@fmax(0,w[:-10].T@(f-f.mean()).flat))"
    w=f'((array([*rb"{key}"]).reshape(-1,2)@[1,91]-3220>>c_[:13]&1)*2-1).T.flat[:{n}].reshape(-1,{h})'
    src=src.split(';w=')[0]+';w='+w+';p='+src.split(';p=')[-1]
    path.with_suffix(".py").write_bytes(src.encode())
