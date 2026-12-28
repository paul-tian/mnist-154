from pathlib import Path
import hashlib,json,sys
import numpy as np
from prepare import SHA
assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()==SHA
ar=np.load(sys.argv[1])
x,y=ar['x_test'],ar['y_test']
assert x.shape==(10000,28,28) and x.dtype==np.uint8
x.flags.writeable=False
models=json.loads(Path('results.json').read_text())
for name in sys.argv[2:] or models:
    n,v,digest=models[name]
    raw=Path(name).read_bytes()
    assert len(raw)==n and all(32<=i<=126 for i in raw)
    assert hashlib.sha256(raw).hexdigest()==digest
    code=compile(raw,name,'exec')
    def predict(im):
        env={'X':im}
        exec(code,env)
        return int(env['p'])
    hits=int((np.array(list(map(predict,x)))==y).sum())
    print(name,n,hits,flush=True)
    assert hits==v
