from pathlib import Path
import numpy as np,sys
def encode(ar):
    dims=[];bn=[];lo=[];hi=[]
    for j,k in enumerate(ar['ks']):
        w=ar[f'w{j}'].astype(int)
        dims.append(len(w))
        if k==9:hi.extend(w.ravel()+4)
        elif k==4:lo.extend((w.ravel()+3)//2)
        else:lo.extend(w.ravel()+1)
        if j<6:
            for t in ['s','b']:
                a=ar[t+str(j)].astype(float)
                v=np.sign(a)*np.sqrt(abs(a))*1200 if t=='s' else a*300
                c=np.rint(v).astype(int)+4096
                assert min(c)>=0 and max(c)<8281,(j,t,min(c),max(c))
                bn.extend(np.column_stack((c%91,c//91)).ravel())
    k=int(min(ar['ks']))
    n=3 if k==4 else 4
    end=90*dims[-2]
    h=np.array(hi).reshape(-1,2)@[1,9]
    r=np.array(lo,dtype=int).reshape(-1,n)@k**np.arange(n)
    key=(np.r_[bn,h,r]+35).astype('u1').tobytes().decode()
    prefix='rb'
    if key.endswith(chr(92)):key=key.replace(chr(92),chr(92)*2);prefix='b'
    nb=len(bn);nh=nb+len(h)
    code=f'from numpy import*;a=array([*{prefix}"{key}"])-35;B=(a[:{nb}].reshape(-1,2)@[1,91]-4096)[:,None,None];W=(a[{nb}:{nh}]//9**c_[:2]%9-4).T.ravel();'
    if lo:
        expr='*2-3' if k==4 else '-1'
        code+=f'W=r_[W[:-{end}],(a[{nh}:]//{k}**c_[:{n}]%{k}{expr}).T.ravel(),W[-{end}:]];'
    return dims,code
def emit(path,policy):
    ds,src=encode(np.load(path))
    body=f"""def f(x):
 w,b=W,B
 x=x[None]/255
 for j,d in enumerate({ds}):
  c,h,_=x.shape
  n=d*c*9
  x=lib.stride_tricks.sliding_window_view(pad(x,1)[1:-1]if j<6 else x,(3,3),(1,2)).transpose(1,2,0,3,4).reshape(-1,c*9)@w[:n].reshape(d,-1).T
  if j==6:return x[0]
  x=x.T.reshape(d,h,h)
  if j%2:x=x[:,:h//2*2,:h//2*2].reshape(d,h//2,2,h//2,2).max((2,4))
  s=b[:d]/1200
  x=fmax(0,x*s*abs(s)+b[d:2*d]/300)
  w=w[n:];b=b[2*d:]
p=f(X)
"""
    if policy!='one':
        gate,kind=policy.split('_')
        body+=f'if diff(sort(p)[-2:])[0]<{gate}:\n q=p\n'
        if kind in ('5','9','zoom','rot','all'):
            body+=' for i,j in '+('[(0,1),(0,-1),(1,0),(-1,0)]' if kind=='5' else 'ndindex(3,3)')+':q=q+f(roll(X,'+('(i,j)' if kind=='5' else '(i-1,j-1)')+',(0,1)))\n'
        if kind in ('zoom','rot','all'):
            pairs={'zoom':'(.91,0),(1.09,0)','rot':'(1,.1),(1,-.1)','all':'(.91,0),(1.09,0),(1,.1),(1,-.1)'}[kind]
            body+=f''' u,v=indices(X.shape)-13.5
 for a,b in {pairs}:
  i,j=clip([u*a+v*b+13.5,v*a-u*b+13.5],0,26.99)
  r,s=int_(i),int_(j)
  i-=r;j-=s
  q=q+2*f((X[r,s]*(1-j)+X[r,s+1]*j)*(1-i)+(X[r+1,s]*(1-j)+X[r+1,s+1]*j)*i)
'''
        body+=' p=q\n'
    src+='exec('+repr(body+'p=argmax(p)')+')'
    assert all(32<=ord(c)<=126 for c in src)
    return src
if __name__=='__main__':
    for p in sys.argv[1:]:
        for pol in ['one','100_5','100_9','100_all']:
            print(p,pol,len(emit(p,pol)))
