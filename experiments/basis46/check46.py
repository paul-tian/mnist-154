"""After training, compare fixed models and check the complete byte programs."""
from pathlib import Path
import json
import numpy as np
from prepare import features,dataset

def W(key):
    return np.frombuffer(key, dtype=np.uint8).astype(np.int64)**np.arange(11,21)[:,None]

def program(key,expr):
    assert len(key) in (46,57) and all(32<=i<127 and i not in (34,92) for i in key)
    return b'from numpy import*;d=gradient;p=argmin([*b"'+key+b'"]**c_[11:21]@'+expr+b')'

def verify(folder,label,src,expected):
    code=compile(src,label,'exec')
    env={}
    pred=[]
    for x in images:
        env['X']=x
        exec(code,env)
        pred.append(int(env['p']))
    np.testing.assert_array_equal(pred,expected)
    (folder/label).write_bytes(src)
    return len(src)

def compare(folder):
    d=np.load((folder if folder.name!='strict' else Path('run'))/'train46.npz')
    x=d['x']
    y=d['y']
    keep=d['keep']
    drop=d['drop']
    assert np.linalg.matrix_rank(x)==len(keep)==46
    f=test[:,keep]
    assert np.max(abs(f@d['T']-test))<1e-7
    merged=baseW.astype(float)@d['T'].T
    assert np.array_equal((f@merged.T).argmin(1),baseline)
    key=(folder/'key.bin').read_bytes()
    result=[]
    for i in range(4):
        b=(folder/f'trial{i}.bin').read_bytes()
        a=W(b)
        result.append(dict(trial=i,selected=key==b,train_correct=int(np.sum((x@a.T).argmin(1)==y)),test_correct=int(np.sum((f@a.T).argmin(1)==labels)),zero_columns=int((a==0).all(0).sum())))
    if folder.name=='strict':
        assert all(t['zero_columns']==0 for t in result)
    pred=(f@W(key).T).argmin(1)
    # Same class offset per feature leaves all predictions unchanged.
    codes=W(bytes(a for a in range(32,127) if a not in (34,92))).astype(float).T
    def center(x): return x-x.mean(axis=1,keepdims=True)
    delta=center(merged.T)[:,None,:]-center(codes)[None,:,:]
    outside=int((np.linalg.norm(delta,axis=2).min(axis=1)/2**63 > 1e-7).sum())
    full=bytearray(b'@'*57)
    for j,c in zip(keep,key): full[j]=c
    expr=b'fft.irfftn(X*d(d(X))).T[:,:3].flat[:57]'
    indices={'strict':b'r_[2,4,5:54:6]', 'run':b'r_[2,4,5:54:6]', 'qr':b'r_[2,4,5,9:40:6,47,52]'}[folder.name]
    short=program(key,b'delete('+expr.split(b'.flat')[0]+b','+indices+b')[:46]')
    literal=verify(folder,'independent.py',short,pred)
    padded=verify(folder,'padded.py',program(full,expr),pred)
    stats=dict(outside_codebook=outside,dropped=drop.tolist(),trials=result,bytes46=literal,bytes_padded=padded,
               lost=int(((pred!=labels)&(baseline==labels)).sum()),gained=int(((pred==labels)&(baseline!=labels)).sum()),
               merged_hits=int(((f@merged.T).argmin(1)==labels).sum()))
    print(folder,stats)
    (folder/'results.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    data=dataset()
    images,labels=data['x_test'],data['y_test']
    test=features(images)
    baseW=W(Path('baseline57.bin').read_bytes())
    baseline=(test@baseW.T).argmin(1)
    print("baseline",np.sum(baseline==labels))
    for folder in [Path('run'), Path('qr'), Path('strict')]:
        compare(folder)
