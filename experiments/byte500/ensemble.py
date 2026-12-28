from verify import *
ar=np.load(sys.argv[1])
x,y=ar['x_test'],ar['y_test']
for name in sys.argv[2:]:
    path=Path(name)
    i,h,l=map(int,path.stem[3:].split('_'))
    spec=specs[i]
    src=path.read_text()
    pre,body=src.split(';z=',1)
    body,tail=body.split(';w=')
    weights,score=tail.split(';p=argmax(')
    assert '/36;' in body
    src=pre+';w='+weights+';p=0\nfor d in 30,36,44:z='+body.replace('/36;','/d;')+';p=p+'+score[:-1]+'\np=argmax(p)'
    src=src.replace("\nfor ", ";exec('for ").replace("\np=argmax", "');p=argmax")
    assert all(32<=ord(b)<=126 for b in src)
    out=Path('avg_'+name)
    out.write_bytes(src.encode())
    q=np.load(path.with_suffix('.npy'))
    sums=0
    for d in [30,36,44]:
        f=hog(x,(*spec[:6],d,*spec[7:]))
        sums+=np.maximum(0,(f-f.mean(1,keepdims=True))@q[:-10*h].reshape(-1,h))@q[-10*h:].reshape(-1,10)
    code=compile(src,str(out),'exec')
    def one(im):
        env={'X':im}
        exec(code,env)
        return int(env['p'])
    pred=np.array([one(im) for im in x])
    assert (pred==sums.argmax(1)).all()
    print(out,len(src),(pred==y).sum(),flush=True)
