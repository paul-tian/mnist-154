from verify import specs
from export import code
import numpy as np,sys
from pathlib import Path
def pack(path):
    i,h,l=map(int,path.stem[3:].split('_'))
    s=specs[i]
    q=np.load(path)
    assert set(q)<=set(range(-1,2)) and (l or not np.any(q==0))
    r=np.r_[q[:-10*h],q[-10*h:].reshape(h,10).T.ravel()]
    f=code(s,'').split('p=argmin')[0].replace('i*(i.T@X@i)/(36*X.sum())','i*i.T@X@i/X.sum()/36').replace(';u,v=',';z%=1;u,v=').replace('1-z%1','1-z').replace('*(z%1)','*z').replace('maximum','fmax').replace('][:,:,None]','][:,None]').replace('f=s@','f=(s@').replace(';f=f**',')**')
    if not l:
        vals=(r.reshape(-1,6)+1)//2@2**np.arange(6)
        vals=np.where((vals<32)|(vals==34),vals+64,vals)
        key=vals.astype('u1').tobytes().decode()
        raw='r'
        if key.endswith(chr(92)):
            raw=''
            key=key.replace(chr(92),chr(92)*2)
        b=f'([*{raw}b"{key}"]>>c_[:6]&1)*2-1'
    else:
        vals=(r.reshape(-1,4)+1)@3**np.arange(4)+35
        key=vals.astype('u1').tobytes().decode().replace(chr(92),chr(92)*2)
        b=f'(array([*b"{key}"])-35)//3**c_[:4]%3-1'
    return f+f'w=({b}).T.reshape(-1,{h});p=argmax(w[-10:]@fmax(0,w[:-10].T@(f-f.mean()).flat))'
for p in sorted(Path('.').glob('net*.npy')):
    if p.stem.endswith("_0"): continue
    p.with_suffix('.py').write_bytes(pack(p).encode())
