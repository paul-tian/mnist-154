import numpy as np,hashlib,sys
from pathlib import Path
data,split,name=sys.argv[1:]
p=np.concatenate([np.load(name+'.'+str(i)+'.npy') for i in range(10)])
y=np.load(data)['y_'+split][-10000:]
src=Path(name).read_bytes()
assert p.shape==y.shape==(10000,)
print(name,split,len(src),int((p==y).sum()),hashlib.sha256(src).hexdigest(),flush=True)
