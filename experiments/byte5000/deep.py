from common import *
def quant(w,k):
    if k==3:return w.round().clamp(-1,1)
    if k==4:return (w.floor()*2+1).clamp(-3,3)
    return w.round().clamp(-4,4)
class Student(nn.Module):
    def __init__(self,dim,k):
        super().__init__()
        self.k=k
        self.ws=nn.ParameterList([nn.Parameter(torch.randn(b,a,3,3,device='cuda')) for a,b in zip(dim,dim[1:])])
        self.norm=nn.ModuleList([nn.BatchNorm2d(b) for b in dim[1:-1]])
    def forward(self,x,t):
        for j,w in enumerate(self.ws):
            w=w/(w.square().mean().sqrt()+1e-6)*(.82 if self.k==3 else .96 if self.k==4 else 1.8)
            q=w+(quant(w,self.k)-w).detach()*t
            last=j==len(self.norm)
            x=F.conv2d(x,q,padding=int(not last))
            if last:return x.flatten(1)/(w.shape[1]*9)**.5*1.9
            if 0<j<4:x=F.max_pool2d(x,2)
            x=self.norm[j](x).relu()
    @torch.no_grad()
    def save(self,name):
        vals={}
        for j,w in enumerate(self.ws):
            w=w/(w.square().mean().sqrt()+1e-6)*(.82 if self.k==3 else .96 if self.k==4 else 1.8)
            vals[f'w{j}']=quant(w,self.k).cpu().numpy()
            if j<len(self.norm):
                bn=self.norm[j]
                s=bn.weight/(bn.running_var+bn.eps).sqrt()
                vals[f's{j}']=s.cpu().numpy()
                vals[f'b{j}']=(bn.bias-s*bn.running_mean).cpu().numpy()
        np.savez(name,k=self.k,**vals)
configs=[(3,[12,20,24,28]),(4,[12,16,20,24]),(3,[12,16,20,24]),(9,[8,12,16,16]),(3,[12,16,16,16,16])]
configs.extend([(3,[12,16,20,24,24]),(4,[8,12,16,20,24]),(9,[8,8,12,16,16])])
def run(n,idx,kd,epochs,seed):
    torch.manual_seed(seed)
    k,c=configs[idx]
    name=f's{n}_{idx}_{kd}_{seed}'
    x,y=data()
    teacher_net=teacher()
    if kd:teacher_net.load_state_dict(torch.load(f't{n}.pt',weights_only=True))
    teacher_net.eval()
    m=Student([1]+c+[10],k).cuda()
    if seed==81:
        with torch.no_grad():
            w=m.ws[0]
            w.copy_(torch.tensor(np.random.default_rng(81).integers(-1,2,tuple(w.shape)),device='cuda'))
            w.requires_grad_(False)
    ema=[w.detach().clone() for w in m.ws]
    opt=torch.optim.AdamW(m.parameters(),lr=.02,fused=True)
    start=time.time()
    for e in range(epochs):
        m.train()
        t=min(1,max(0,(e/epochs-.21)*2.4))
        opt.param_groups[0]['lr']=.00015+.012*(1+np.cos(min(1,e/(epochs-10))*np.pi)) if e<epochs-10 else .002
        for i in torch.randperm(n,device='cuda').split(512):
            a=aug(x[i],1.1 if e<epochs*.87 else .8)
            opt.zero_grad()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=m(a,t).float()
                loss=F.cross_entropy(p,y[i])
                if kd:
                    with torch.no_grad():z=teacher_net(a).float()
                    loss=loss*.35+F.cross_entropy(p/2,(z/2).softmax(1))*2.6
            loss.backward();opt.step()
            with torch.no_grad():
                for param,shadow in zip(m.ws,ema):shadow.lerp_(param,.025)
        if e==epochs-11:
            with torch.no_grad():
                for param,shadow in zip(m.ws,ema):
                    param.copy_(shadow);param.requires_grad_(False)
            opt=torch.optim.AdamW(m.norm.parameters(),lr=.001,fused=True)
        if e%10==9 or e==epochs-1:
            m.eval()
            with torch.no_grad():
                val=int((torch.cat([m(a,t) for a in x[50000:].split(512)]).argmax(1)!=y[50000:]).sum()) if n==50000 else None
                print(name,e+1,round(time.time()-start,1),round(t,2),val,flush=True)
    m.save(name)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
