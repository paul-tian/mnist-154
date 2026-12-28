from feat import *
from blocks import fit_teacher
import concurrent.futures as cf,sys
ds=np.load(sys.argv[1])
y=ds['y_train']
x=ds['x_train']
def screen(s):
    f=feat(x[np.r_[:15000,50000:60000]],s)
    f=f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-15)
    w=fit_teacher(f[:15000],y[:15000],.03)
    hits=int(((f[15000:]@w).argmax(1)==y[50000:]).sum())
    print(hits,len(expr(s))+28+f.shape[1],*s,flush=True)
if __name__=='__main__':
    todo=[(d,n,w,a,g,b,38,t) for d,n,w,a in [(5,8,14,4),(5,8,9,4),(5,6,12,4),(6,8,9,3.6),(6,6,12,3.6),(4,8,15,5)] for g,b,t in product([0,1,3],[0,1],[0,.5])]
    with cf.ThreadPoolExecutor(5) as pool:list(pool.map(screen,todo))
