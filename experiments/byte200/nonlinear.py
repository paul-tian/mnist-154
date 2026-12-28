"""Diagnostic only. Uses many training landmarks and does not fit the byte budget."""
import sys, numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter
def hog(images):
    r=np.arange(28)-13.5
    S=np.sin(np.outer(np.arange(1,8),np.arange(1,29))*np.pi/29)
    parts=[]
    for i in range(0,len(images),250):
        x=images[i:i+250].astype(float)
        a=(r@x@r)/(x.sum((1,2))*40)
        col=13.5+r[None,None,:]+a[:,None,None]*r[None,:,None]
        left=np.floor(col).astype(int)
        s=col-left
        img=np.take_along_axis(x,left%28,2)*(1-s)+np.take_along_axis(x,(left+1)%28,2)*s
        u,v=np.gradient(gaussian_filter(img,(0,.55,.55)),axis=(1,2))
        f=[]
        for angle in np.arange(8)*np.pi/4:
            score=np.maximum(0,u*np.cos(angle)+v*np.sin(angle))
            f.append((S@(score**3/(1+u*u+v*v)**1.18)@S.T).reshape(len(x),-1))
        h=np.hstack(f)
        parts.append(h/np.linalg.norm(h,axis=1,keepdims=True))
    return np.vstack(parts)

def fit(f,y,count=4096):
    from scipy.linalg import cho_factor,cho_solve
    z=f[:count]
    A=np.zeros((count,count));B=np.zeros((count,10))
    for i in range(0,len(f),2000):
        a=(f[i:i+2000]@z.T)**5
        A+=a.T@a
        B+=a.T@np.eye(10)[y[i:i+2000]]
    return z,cho_solve(cho_factor(A+.003*np.eye(count)),B)
if __name__=='__main__':
    data=np.load(sys.argv[1])
    y=data['y_train']
    f=hog(data['x_train'])
    print('HOG features',f.shape,flush=True)
    np.save('hog.npy',f)
    z,coef=fit(f[:50000],y[:50000])
    print('Nonlinear validation',(((f[50000:]@z.T)**5@coef).argmax(1)==y[50000:]).mean())
