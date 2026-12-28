from pathlib import Path
import numpy as np,sys

def emit(path,tta=False):
    ar=np.load(path)
    k=int(ar['k'])
    step={3:4,4:3,9:2}[k]
    dims=[ar[f'w{i}'].shape[0] for i in range((len(ar.files)+1)//3)]
    raw=[];bn=[]
    for i,d in enumerate(dims):
        w=ar[f'w{i}'].astype(int).ravel()
        raw.extend((w+3)//2 if k==4 else w+k//2)
        if i<len(dims)-1:
            for a,scale in [('s',1024),('b',768)]:
                v=np.rint(ar[f'{a}{i}']*scale).astype(int)+4096
                if a=='s':v[~ar[f'w{i}'].any(axis=(1,2,3))]=4096
                assert min(v)>=0 and max(v)<8281
                bn.extend(np.stack([v%91,v//91],axis=1).ravel())
    vals=np.pad(raw,(0,-len(raw)%step)).reshape(-1,step)@k**np.arange(step)
    key=(np.r_[bn,vals]+35).astype('u1').tobytes().decode()
    assert not key.endswith(chr(92))
    z='*2-3' if k==4 else '-'+str(k//2)
    src=f'from numpy import*;a=array([*rb"{key}"])-35;b=a[:{len(bn)}].reshape(-1,2)@[1,91]-4096;w=(a[{len(bn)}:]//{k}**c_[:{step}]%{k}{z}).T.ravel();'
    layer=f'for d in {",".join(map(str,dims))}:c,h,_=x.shape;n=d*c*9;x=lib.stride_tricks.sliding_window_view(pad(x,((0,0),(1,1),(1,1)))if d!=10 else x,(3,3),(1,2)).transpose(1,2,0,3,4).reshape(-1,c*9)@w[:n].reshape(d,-1).T;w=w[n:];x=x.T.reshape(d,h,h)if d!=10 else x;x=x[:,:h//2*2,:h//2*2].reshape(d,h//2,2,h//2,2).max((2,4))if h>3 else x;x=fmax(0,x*b[:d,None,None]/1024+b[d:d*2,None,None]/768)if d!=10 else x;b=b[2*d:]'
    idx=int(Path(path).stem.split('_')[1])
    if idx>=5:layer=layer.replace('if h>3','if h>3 and c>1')
    if idx==5:
        layer=layer.replace('pad(x,((0,0),(1,1),(1,1)))','pad(x,1)[1:-1]').replace('x=lib.', 'x=einsum("ijklm,oilm->ojk",lib.').replace('.transpose(1,2,0,3,4).reshape(-1,c*9)@w[:n].reshape(d,-1).T',',w[:n].reshape(d,c,3,3))').replace('x=x.T.reshape(d,h,h)if d!=10 else x;','')
    if tta:
        src+="p=0;W=w;B=b;exec(\"for i,j in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]:w=W;b=B;x=roll(X,(i,j),(0,1))[None]/255;exec('"+layer+"');p=p+x\");p=argmax(p)"
    else:src+="x=X[None]/255;exec('"+layer+"');p=argmax(x)"
    if idx==5 and tta:src=src.replace('einsum("ijklm,oilm->ojk",','einsum(S,').replace('p=0;', 'S="ijklm,oilm->ojk";p=0;')
    return src
if __name__=='__main__':
    for a in sys.argv[1:]:
        for t in (0,1):
            s=emit(a,t)
            assert all(32<=ord(i)<=126 for i in s)
            env={'X':np.zeros((28,28),'u1')}
            exec(s,env)
            print(a,t,len(s))
            Path(Path(a).stem+f'_{t}.py').write_bytes(s.encode())
