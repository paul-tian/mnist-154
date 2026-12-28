from teach import *
# Configuration, number of teachers, seed are independent.
layouts=[
 ([16,16,20,24,24,28],[9,9,4,4,4,4,9]),
 ([12,12,16,20,24,24],[9]*7),
 ([16,16,24,24,32,32],[9,9,3,3,3,3,9])]
def qweight(w,k):
    a=w/(w.square().mean().sqrt()+1e-7)*{3:.82,4:.9,9:1.65}[k]
    q=(a.floor()*2+1).clamp(-3,3) if k==4 else a.round().clamp(-(k//2),k//2)
    return a,q
class Student(nn.Module):
    def __init__(self,index):
        super().__init__()
        sizes,self.ks=layouts[index]
        self.ws=nn.ParameterList([nn.Parameter(torch.randn(d,c,3,3,device='cuda')) for c,d in zip([1]+sizes,sizes+[10])])
        self.bn=nn.ModuleList(nn.BatchNorm2d(c) for c in sizes)
    def forward(self,x,r):
        for j,(w,k) in enumerate(zip(self.ws,self.ks)):
            a,q=qweight(w,k)
            x=F.conv2d(x,a+(q-a).detach()*r,padding=int(j<6))
            if j==6:return x.flatten(1)*.075
            if j in (1,3,5):x=F.max_pool2d(x,2)
            x=self.bn[j](x).relu()
    @torch.no_grad()
    def save(self,name):
        vals={'ks':self.ks}
        for j,(w,k) in enumerate(zip(self.ws,self.ks)):
            q=qweight(w,k)[1]
            vals[f'w{j}']=q.cpu().numpy()
            if j<6:
                bn=self.bn[j]
                s=bn.weight/(bn.running_var+bn.eps).sqrt()
                vals[f'b{j}']=(bn.bias-s*bn.running_mean).cpu().numpy()
                vals[f's{j}']=torch.where(q.abs().sum((1,2,3))>0,s,0).cpu().numpy()
        np.savez(name,**vals)
def fit(n,index,nt,epochs):
    x,y=data()
    torch.manual_seed(122)
    m=Student(index).cuda()
    ts=[]
    for v in range(nt):
        t=teacher();t.load_state_dict(torch.load(f't{n}_{v}.pt',weights_only=True))
        ts.append(t.eval())
    name=f'm{n}_{index}_{nt}'
    ema=[p.detach().clone() for p in m.ws]
    opt=torch.optim.AdamW(m.parameters(),fused=True)
    start=time.time()
    for ep in range(epochs):
        m.train()
        alpha=min(1,max(0,(ep/epochs-.18)*2.7))
        opt.param_groups[0]['lr']=.0002+.013*(1+np.cos(min(1,ep/(epochs-10))*np.pi)) if ep<epochs-10 else .0014
        for i in torch.randperm(n,device='cuda').split(512):
            a=distort(x[i],ep%2)
            opt.zero_grad()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=m(a,alpha).float()
                with torch.no_grad():z=sum(t(a).float() for t in ts)/nt
                loss=.35*F.cross_entropy(p,y[i])+2.6*F.cross_entropy(p/2,(z/2).softmax(1))
            loss.backward();opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema,list(m.ws),.022)
        if ep==epochs-11:
            with torch.no_grad():
                for w,e in zip(m.ws,ema):w.copy_(e);w.requires_grad_(False)
            opt=torch.optim.AdamW(m.bn.parameters(),fused=True)
        if ep%10==9:
            m.eval()
            with torch.no_grad():
                err=int((torch.cat([m(a,alpha) for a in x[n:].split(512)]).argmax(1)!=y[n:]).sum()) if n<60000 else None
                print(name,ep+1,round(time.time()-start,1),round(alpha,2),err,flush=True)
    m.save(name)
if __name__=='__main__':
    for job in sys.argv[1:]:fit(*map(int,job.split(',')))
