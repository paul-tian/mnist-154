import sys
import numpy as np
from family import *
from concurrent.futures import ThreadPoolExecutor
from blocks import fit_teacher
ar=np.load(sys.argv[1])
x=ar["x_train"];y=ar["y_train"]
idx=np.r_[0:16000,50000:60000]
def test(s):
    f=extract(x[idx],s)
    f=f/np.linalg.norm(f,axis=1,keepdims=True)
    t=fit_teacher(f[:16000],y[:16000],.04)
    val=((f[16000:]@t).argmax(1)==y[50000:]).mean()
    print(round(100*val,3),np.linalg.matrix_rank(f[:16000]),*s,flush=True)
with ThreadPoolExecutor(5) as pool: list(pool.map(test,specs()))
