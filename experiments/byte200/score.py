import sys, json, numpy as np
from pathlib import Path
from family import extract,export
data=np.load(sys.argv[1])
results=[]
for label,choice in json.loads(Path('selection.json').read_text()).items():
    name='model_'+label
    row=json.loads(Path(name+'.json').read_text())
    key=row['key'].encode()
    spec=row['spec']
    src=Path(name+'.py').read_bytes()
    assert src==export(spec,key) and len(src)<=200 and all(32<=c<=126 for c in src)
    assert choice['spec']==spec
    code=compile(src,name,'exec')
    env={}
    pred=[]
    images=data['x_test']
    for im in images:
        env['X']=im
        exec(code,env)
        pred.append(env['p'])
    w=np.frombuffer(key,'u1').astype(np.int64)**np.arange(11,21)[:,None]
    np.testing.assert_array_equal(pred,(extract(images,spec)@w.T).argmin(1))
    hits=int(np.sum(data['y_test']==pred))
    row.update(label=label,validation=choice['validation'],test=hits)
    print(label,len(src),len(key),row['rank'],row['zeros'],hits,flush=True)
    results.append(row)
Path('scores.json').write_text(json.dumps(results,indent=2))
