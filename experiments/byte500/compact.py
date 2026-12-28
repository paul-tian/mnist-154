from mlptrain import *
from export import code
def emit(q,s,h,l):
    k=4 if l else 6
    base=3 if l else 2
    a=q+1 if l else (q+1)//2
    packed=np.pad(a,(0,-len(q)%k)).reshape(-1,k)@base**np.arange(k)+35
    key=packed.astype('u1').tobytes().decode().replace(chr(92),chr(92)*2)
    pre=code(s,'').split('p=argmin')[0]
    bit='3**c_[:4]%3-1' if l else '2**c_[:6]%2*2-1'
    return pre+f'w=((array([*b"{key}"])-35)//{bit}).T.ravel()[:{len(q)}];p=argmax(maximum(0,(f.ravel()-f.mean())@w[:-{10*h}].reshape(-1,{h}))@w[-{10*h}:].reshape(-1,10))'
specs=[(5,6,4,9,6,.7,36,.35,0),(4,6,5,14,6,.7,36,.4,.25),(5,8,4,9,6,.7,36,.35,0),(4,8,5,12,6,.7,36,.35,0)]
if __name__=='__main__':
    ar=np.load(sys.argv[1])
    y=torch.tensor(ar['y_train'],device=dev,dtype=torch.long)
    for i,options in [(0,[(32,1),(48,1),(36,0),(48,0),(60,0)]),(2,[(48,1),(36,0),(48,0)]),(1,[(48,1),(60,0)])]:
        f=data(ar['x_train'],specs[i])
        for h,l in options:
            if not l:
                _,v=train(f,y,h,159,levels=l)
                print('val',i,h,l,v,flush=True)
                if v<9870:continue
            q,_=train(f,y,h,159,60000,levels=l)
            src=emit(q,specs[i],h,l)
            name=f'net{i}_{h}_{l}'
            Path(name+'.py').write_bytes(src.encode())
            np.save(name,q)
            print(name,len(src),flush=True)
