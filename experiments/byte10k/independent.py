from pathlib import Path
import numpy as np,torch,sys
import torch.nn.functional as F
torch.set_num_threads(5)
data,split,*names=sys.argv[1:]
a=np.load(data)
x=torch.tensor(a['x_'+split][-10000:],dtype=torch.float64)[:,None]/255
def run(name):
    stem=Path(name).stem
    base,policy=stem.split('__')
    d=np.load(base+'.npz')
    params=[]
    for j in range(7):
        w=torch.tensor(d['w'+str(j)],dtype=torch.float64)
        if j<6:
            s=torch.tensor(d['s'+str(j)],dtype=torch.float64)
            s=(s.sign()*s.abs().sqrt()*1200).round()/1200
            s=(s*s.abs())[None,:,None,None]
            b=(torch.tensor(d['b'+str(j)],dtype=torch.float64)*300).round()[None,:,None,None]/300
        params.append((w,s,b))
    def model(a):
        out=[]
        for z in a.split(96):
            for j,(w,s,b) in enumerate(params):
                z=F.conv2d(z,w,padding=int(j!=6))
                if j<6:
                    if j%2:z=F.max_pool2d(z,2)
                    z=(s*z+b).relu()
            out.append(z.flatten(1))
        return torch.cat(out)
    y=model(x)
    count=0
    if policy!='one':
        threshold,kind=policy.split('_')
        mask=-y.topk(2).values.diff().flatten()<int(threshold)
        count=int(mask.sum())
        sub=x[mask]
        shifts=[(0,1),(0,-1),(1,0),(-1,0)]
        if kind!='5':shifts.extend([(0,0),(1,1),(1,-1),(-1,1),(-1,-1)])
        for ij in shifts:y[mask]+=model(sub.roll(ij,(2,3)))
        for k,l in [(.91,0),(1.09,0),(1,.1),(1,-.1)]:
            if kind=='all' or (kind=='zoom' and not l) or (kind=='rot' and l):
                theta=x.new_tensor([[k,-l,0],[l,k,0]])[None].expand(len(sub),2,3)
                grid=F.affine_grid(theta,sub.shape,align_corners=True).clamp(-1,26.99/13.5-1)
                y[mask]+=2*model(F.grid_sample(sub,grid,align_corners=True))
    p=np.concatenate([np.load(name+'.'+str(i)+'.npy') for i in range(10)])
    mismatches=int((y.argmax(1).numpy()!=p).sum())
    print(name,count,mismatches,flush=True)
    assert not mismatches
for name in names:run(name)
