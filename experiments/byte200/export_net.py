"""Emit self-contained printable NumPy programs. Each byte holds four trits or two base-9 digits."""
import numpy as np
from pathlib import Path
import sys,json,re
from low import infer
from nonlinear import hog
def export_net(d,h,k,raw):
    # Replace backslash with the unused character 't' (116).
    assert min(raw)>=35 and max(raw)<=115
    encoded=raw.replace(b'\\',b't').decode()
    head=f'''from numpy import*;r=arange(28)-13.5;i=c_[:28];x=i.T+(r@X@r)*r[:,None]/(40*X.sum());j=floor(x).astype(int);v=x-j;y=X[i,j%28]*(1-v)+X[i,(j+1)%28]*v;g=exp(-arange(-2,3)**2/.605);G=sum([a*pad(eye(28),((2,2),(0,0)),'symmetric')[l:l+28]for l,a in enumerate(g/g.sum())],0);u,v=gradient(G@y@G.T);s=sin(c_[1:8]*r_[1:29]*pi/29);x=array([s@(maximum(0,u*cos(a)+v*sin(a))**3/(1+u*u+v*v)**1.18)@s.T for a in arange(8)*pi/4]).ravel();j=arange(392);x=x[argsort(((j%7+1)**2+(j//7%7+1)**2)*400+j)[:{d}]];w=array([*b"{encoded}"]);w=((where(w==116,92,w)-35)//{2*k+1}**c_[:{4 if k==1 else 2}]%{2*k+1}-{k}).T.ravel();p=argmax(maximum(0,r_[x/linalg.norm(x),.25]@w[:-{h*10}].reshape(-1,{h}))@w[-{h*10}:].reshape({h},10))'''
    assert head.isascii() and head.isprintable()
    return head.encode()
if __name__=='__main__':
    ar=np.load(sys.argv[1])
    features=hog(ar['x_test'])
    summary=[]
    for path in sorted(Path('.').glob('low*.bin')):
        d,h,k=map(int,re.findall(r'\d+',path.stem))
        src=export_net(d,h,k,path.read_bytes())
        pred=infer(features,d,h,k,path.read_bytes())
        env={};code=compile(src,'net','exec')
        for x,ans in zip(ar['x_test'],pred):
            env['X']=x
            exec(code,env)
            assert env['p']==ans
        hits=int((pred==ar['y_test']).sum())
        path.with_suffix('.py').write_bytes(src)
        summary.append(dict(program=path.with_suffix('.py').name,d=d,h=h,levels=2*k+1,chars=path.stat().st_size,bytes=len(src),test=hits))
        print(summary[-1],flush=True)
    Path('nets.json').write_text(json.dumps(summary,indent=2))
