"""Check the literal predictions against a separate PyTorch implementation."""
import numpy as np,sys,torch
from torch.nn import functional as F
from pathlib import Path
torch.set_num_threads(5)
data,*files=sys.argv[1:]
test=np.load(data)
x=torch.tensor(test['x_test'],dtype=torch.float32)[:,None]/255
for f in files:
    tag=f[f.index('s60000'):].rsplit('_',1)[0]
    mode=int(Path(f).stem.split('_')[-1])
    idx=int(tag.split('_')[1])
    ar=np.load(tag+'.npz')
    count=(len(ar.files)+1)//3
    params=[]
    for j in range(count):
        w=torch.from_numpy(ar[f'w{j}'])
        if j<count-1:
            b=7 if f.startswith('mini') else 768
            s=torch.tensor(np.rint(ar[f's{j}']*1024)/1024)[None,:,None,None]
            bias=torch.tensor(np.rint(ar[f'b{j}']*b)/b)[None,:,None,None]
        params.append((w,s,bias))
    def classify(z):
        for j,(w,s,bias) in enumerate(params):
            last=j==count-1
            z=F.conv2d(z,w,padding=int(not last))
            if last:return z.flatten(1)
            if (j in (1,2,3) if idx>=5 else j<3):z=F.max_pool2d(z,2)
            z=(z*s+bias).relu()
    shifts=[(0,0),(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]
    scores=sum(torch.cat([classify(batch.roll(t,(2,3))) for batch in x.split(256)]) for t in shifts[:{0:1,1:5,9:9}[mode]])
    preds=np.concatenate([np.load(f+'.'+str(i)+'.npy') for i in range(10)])
    print(f,int((scores.argmax(1).numpy()!=preds).sum()),flush=True)
