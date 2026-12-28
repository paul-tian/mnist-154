import numpy as np
def directions(spec):
    d,n,step,w,degree,power,den,pool,angle=spec
    i=np.arange(28)-13.5
    a=np.pi*2/n*(np.arange(n)+angle)
    s=np.exp(-(i-(np.arange(d)[:,None]-(d-1)/2)*step)**2/w)
    return i,a,s
def hog(x,spec):
    d,n,step,w,degree,power,den,pool,angle=spec
    r,a,s=directions(spec)
    out=[]
    for j in range(0,len(x),300):
        z=x[j:j+300].astype(float)
        skew=(r@z@r)/(den*z.sum((1,2))+1e-12)
        col=np.arange(28)+skew[:,None,None]*r[None,:,None]
        left=np.floor(col).astype(int)
        b=col-left
        v=np.take_along_axis(z,left%28,axis=2)*(1-b)+np.take_along_axis(z,(left+1)%28,axis=2)*b
        u,v=np.gradient(v,axis=(1,2))
        planes=[]
        factor=(1+u*u+v*v)**((power-degree)*.5)
        for t in a:
            plane=np.maximum(0,np.cos(t)*u+np.sin(t)*v)**degree *factor
            planes.append(s@plane@s.T)
        f=np.stack(planes,1)
        if pool>0:f=f**pool
        elif pool==0:f=np.log1p(f)
        else:f=f/(np.mean(f,axis=1,keepdims=True)+1)**(-pool)
        out.append(f.reshape(len(v),-1))
    return np.vstack(out)
