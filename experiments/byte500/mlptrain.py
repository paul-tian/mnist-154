import torch,numpy as np,time,sys,json
from shape import hog
from pathlib import Path
torch.set_num_threads(4)
dev='mps' if torch.backends.mps.is_available() else 'cpu'
def data(X,spec):
    f=hog(X,spec)
    return torch.tensor(f/np.linalg.norm(f,axis=1,keepdims=True),device=dev,dtype=torch.float32)
def train(x,y,h,seed,n=50000,epochs=80,levels=1):
    torch.manual_seed(seed)
    d=x.shape[1]
    # remove common-mode component via mean-centering per image
    z=x-x.mean(1,keepdim=True)
    z=torch.nn.functional.normalize(z)
    A=torch.nn.Parameter(torch.randn(d,h,device=dev))
    B=torch.nn.Parameter(torch.randn(h,10,device=dev))
    opt=torch.optim.Adam([A,B],lr=.015)
    def fw(i,ratio):
        def quant(a):
            v=a/(a.square().mean().sqrt()+1e-8)*(.95 if levels==1 else 1.7)
            return v+((v.sign() if levels==0 else v.round().clamp(-levels,levels))-v).detach()*ratio
        m=torch.relu(z[i]@quant(A))
        return torch.nn.functional.normalize(m)@quant(B)*(6 if levels==1 else 4)
    for ep in range(epochs):
        alpha=min(1,max(0,(ep/epochs-.18)*2.2))
        for group in opt.param_groups:group['lr']=.00045+.014*(1+np.cos(np.pi*ep/epochs))
        for idx in torch.randperm(n,device=dev).split(512):
            opt.zero_grad()
            loss=torch.nn.functional.cross_entropy(fw(idx,alpha),y[idx],label_smoothing=.005)
            loss.backward()
            opt.step()
    with torch.no_grad():
        q=torch.cat([(a.sign() if levels==0 else (a/a.square().mean().sqrt()*(.95 if levels==1 else 1.7)).round().clamp(-levels,levels)).ravel() for a in [A,B]]).cpu().numpy().astype(int)
        return q,int((fw(slice(50000,None),1).argmax(1)==y[50000:]).sum().item())
if __name__=='__main__':
    ar=np.load(sys.argv[1])
    y=torch.tensor(ar['y_train'],device=dev,dtype=torch.long)
    for spec in [(5,6,4,9,6,.7,36,.35,0),(4,6,5,14,6,.7,36,.4,.25),(5,8,4,9,6,.7,36,.35,0)]:
        f=data(ar['x_train'],spec)
        for h in [8,16,24,32,48]:
            q,v=train(f,y,h,159)
            print(spec,h,len(q)//4,v,flush=True)
