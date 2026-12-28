from pathlib import Path
import numpy as np,sys
y=np.load(sys.argv[1])['y_test']
all_wrong=[]
for name in sys.argv[2:]:
    p=np.concatenate([np.load(name+'.'+str(i)+'.npy') for i in range(10)])
    all_wrong.append(p!=y)
a=np.stack(all_wrong)
print('programs',len(a),'wrong for all',a.all(0).sum(),'wrong for any',a.any(0).sum())
print('error count histogram',np.bincount(a.sum(0)))
