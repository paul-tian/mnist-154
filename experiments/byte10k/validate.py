from emit import *
import time,json
def functions(path):
    src=emit(path,'one')
    env={}
    exec(src.split(';exec(')[0],env)
    import ast
    exec(ast.literal_eval(src.split(';exec(')[1][:-1]).split('p=f(X)')[0],env)
    return env['f']
def evaluate(path,file):
    a=np.load(file);x=a['x_train'][50000:];y=a['y_train'][50000:]
    f=functions(path)
    scores=np.stack([f(im) for im in x])
    g=np.diff(np.sort(scores)[:,-2:])[:,0]
    print(path,'one',(scores.argmax(1)!=y).sum(),np.percentile(g,[1,5,10,50]),flush=True)
    rows=[]
    u,v=np.indices((28,28))-13.5
    def warp(X,a,b):
        i,j=np.clip([u*a+v*b+13.5,v*a-u*b+13.5],0,26.99)
        r,s=i.astype(int),j.astype(int)
        i-=r;j-=s
        return (X[r,s]*(1-j)+X[r,s+1]*j)*(1-i)+(X[r+1,s]*(1-j)+X[r+1,s+1]*j)*i
    thresholds=[int(np.percentile(g,t))+1 for t in [1,3,6,10]]
    worst=g<thresholds[-1]
    sub=x[worst]
    def vote(t):return np.stack([f(t(im)) for im in sub])
    v5=scores[worst]+sum(vote(lambda im:np.roll(im,t,(0,1))) for t in [(1,0),(-1,0),(0,1),(0,-1)])
    v9=v5+scores[worst]+sum(vote(lambda im:np.roll(im,t,(0,1))) for t in [(1,1),(-1,1),(1,-1),(-1,-1)])
    zoom=2*sum(vote(lambda im:warp(im,t,0)) for t in [.91,1.09])
    rot=2*sum(vote(lambda im:warp(im,1,t)) for t in [.1,-.1])
    rows.append([int((scores.argmax(1)!=y).sum()),10000,'one',len(emit(path,'one')),0])
    for gate in thresholds:
        mask=g<gate
        for name,total,extra in [('5',v5,4),('9',v9,9),('zoom',v9+zoom,11),('rot',v9+rot,11),('all',v9+zoom+rot,13)]:
            p=scores.copy()
            p[mask]=total[mask[worst]]
            pol=f'{gate}_{name}'
            rows.append([int((p.argmax(1)!=y).sum()),int(10000+mask.sum()*extra),pol,len(emit(path,pol)),int(mask.sum())])
    rows.sort()
    Path(path+'.json').write_text(json.dumps(rows,indent=1))
    print(path,rows[:3],flush=True)
if __name__=='__main__':evaluate(sys.argv[2],sys.argv[1])
