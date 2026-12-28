import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,time,sys
torch.set_num_threads(3)
torch.backends.cudnn.allow_tf32=True
torch.backends.cuda.matmul.allow_tf32=True
torch.manual_seed(719)
def data():
    a=np.load('mnist.npz')
    return torch.tensor(a['x_train'],device='cuda',dtype=torch.float32)[:,None]/255,torch.tensor(a['y_train'],device='cuda',dtype=torch.long)
def aug(x,strength=1.):
    b=len(x)
    t=(torch.rand(b,2,3,device='cuda')-.5)*(.28*strength)
    t[:,0,0]+=1;t[:,1,1]+=1
    g=F.affine_grid(t,x.shape,align_corners=False)
    return F.grid_sample(x,g,align_corners=False)
def teacher():
    a=[];c=1
    for d in (32,64,96):
        a.extend([nn.Conv2d(c,d,3,padding=1,bias=False),nn.BatchNorm2d(d),nn.GELU(),nn.Conv2d(d,d,3,padding=1,bias=False),nn.MaxPool2d(2),nn.BatchNorm2d(d),nn.GELU(),nn.Dropout2d(.1)])
        c=d
    return nn.Sequential(*a,nn.Flatten(),nn.Linear(864,10)).to('cuda',memory_format=torch.channels_last)
if __name__=='__main__':
    n=int(sys.argv[1])
    x,y=data()
    m=teacher()
    opt=torch.optim.AdamW(m.parameters(),lr=.003,fused=True)
    start=time.time()
    for e in range(30):
        m.train()
        opt.param_groups[0]['lr']=.0001+.002*(1+np.cos(e*np.pi/30))
        for i in torch.randperm(n,device='cuda').split(512):
            opt.zero_grad()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=F.cross_entropy(m(aug(x[i])),y[i])
            loss.backward();opt.step()
        if e%5==4:
            m.eval()
            with torch.no_grad():
                val=int((torch.cat([m(a) for a in x[50000:].split(512)]).argmax(1)!=y[50000:]).sum()) if n==50000 else None
                print(e+1,round(time.time()-start,1),val,flush=True)
    torch.save(m.state_dict(),f't{n}.pt')
