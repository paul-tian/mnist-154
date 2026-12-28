from common import *
def distort(x,v):
    b=len(x)
    t=(torch.rand(b,2,3,device='cuda')-.5)*.25
    t[:,0,0]+=1;t[:,1,1]+=1
    g=F.affine_grid(t,x.shape,align_corners=False)
    if v:
        noise=torch.randn(b,2,4,4,device='cuda')*.036
        g+=F.interpolate(noise,28,mode='bicubic',align_corners=False).permute(0,2,3,1)
    x=F.grid_sample(x,g,align_corners=False)
    if v:
        x=x+(F.max_pool2d(x,3,1,1)-x)*torch.rand(b,1,1,1,device='cuda')*.24
    return x
def train(n,v,x,y):
    torch.manual_seed(1529+v)
    m=teacher()
    opt=torch.optim.AdamW(m.parameters(),lr=.003,fused=True)
    start=time.time()
    for e in range(50):
        m.train()
        opt.param_groups[0]['lr']=.00006+.00165*(1+np.cos(e*np.pi/50))
        for i in torch.randperm(n,device='cuda').split(512):
            opt.zero_grad()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=F.cross_entropy(m(distort(x[i],v)),y[i])
            loss.backward();opt.step()
        if e%10==9:
            m.eval()
            with torch.no_grad():
                err=int((torch.cat([m(a) for a in x[n:].split(512)]).argmax(1)!=y[n:]).sum()) if n<60000 else None
                print(n,v,e+1,round(time.time()-start,1),err,flush=True)
    torch.save(m.state_dict(),f't{n}_{v}.pt')
    return m
if __name__=='__main__':
    x,y=data()
    for n in map(int,sys.argv[1:]):
        ms=[train(n,v,x,y) for v in [0,1]]
        if n<60000:
            with torch.no_grad():
                s=0
                for i,j in [(0,0),(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]:
                    s+=sum(torch.cat([m(a.roll((i,j),(2,3))) for a in x[n:].split(512)]) for m in ms)
                    print('ensemble',i,j,int((s.argmax(1)!=y[n:]).sum()),flush=True)
