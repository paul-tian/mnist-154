import numpy as np
from itertools import product
# One expression tree for batch extraction and code export.
def expr(spec):
    d,n,width,amp,gamma,blur,desk,sqrt=spec
    a='from numpy import*;'
    if desk:
        a+='i=c_[-14:14];'
        a+=f'X=X[i+14,(i.T+14+i*(i.T@X@i)//int({desk}*X.sum()))%28];'
    if blur:
        a+='X=X*1.;X=X[2:]+2*X[1:-1]+X[:-2];X=X[:,2:]+2*X[:,1:-1]+X[:,:-2];'
    a+='u,v=gradient(X);'
    a+=f't=c_[:{n},None]*pi*2/{n};'
    # replace c_[:n,None] which yields (n,1) with explicit axes
    a=a.replace(f'c_[:{n},None]',f'c_[:{n}][:,:,None]')
    a+=f's=exp(-((c_[:{d}]*{amp}+{(27-2*blur-(d-1)*amp)/2:g}-r_[:{28-2*blur}])**2)/{width});'
    z='maximum(0,u*cos(t)+v*sin(t))'
    if gamma==1:z+='**3/(1+u*u+v*v)**1.2'
    if gamma==2:z+='**2/(1+hypot(u,v))'
    if gamma==3:z+='**3/(1+u*u+v*v)'
    a+='f=(s@('+z+')@s.T)'
    if sqrt:a+=f'**{sqrt}'
    return a+';'
def feat(x,spec):
    d,n,width,amp,gamma,blur,desk,sqrt=spec
    t=np.arange(n)*np.pi*2/n
    s=np.exp(-((np.arange(d)[:,None]*amp+(27-2*blur-(d-1)*amp)/2-np.arange(28-2*blur))**2)/width)
    r=np.arange(-14,14)
    out=[]
    for i in range(0,len(x),256):
        X=x[i:i+256].astype(float)
        if desk:
            shifts=(r@X@r)[:,None]*r//(X.sum((1,2))[:,None]*desk)
            X=np.take_along_axis(X,(np.arange(28)+shifts[:,:,None].astype(int))%28,2)
        if blur:
            X=X[:,2:]+2*X[:,1:-1]+X[:,:-2]
            X=X[:,:,2:]+2*X[:,:,1:-1]+X[:,:,:-2]
        u,v=np.gradient(X,axis=(1,2))
        norm=[1,(1+u*u+v*v)**1.2,1+np.hypot(u,v),1+u*u+v*v][gamma]
        z=[]
        for theta in t:
            raw=np.maximum(0,u*np.cos(theta)+v*np.sin(theta))
            a=s@(raw**[1,3,2,3][gamma]/norm)@s.T
            z.append(a**sqrt if sqrt else a)
        out.append(np.stack(z,axis=1).reshape(len(X),-1))
    return np.vstack(out)
