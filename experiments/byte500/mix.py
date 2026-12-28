from verify import *
ar=np.load(sys.argv[1])
x,y=ar['x_test'],ar['y_test']
for tag,ds in [('shape0',[27,33,41]),('shape2',[31,38,47])]:
    path=Path('final_'+tag+'.py')
    r=json.loads(path.with_suffix('.json').read_text())
    spec=r['spec']
    src=path.read_text().replace(';z=',";f=0;exec('for d in "+','.join(map(str,ds))+":z=").replace(f'/({spec[6]}*X.sum())','/X.sum()/d').replace(';f=log',';f=f+log').replace(';p=argmin',"');p=argmin")
    out=Path('avg_'+path.name)
    print(len(src),flush=True)
    assert len(src)<=500
    out.write_bytes(src.encode())
    w=np.frombuffer(r['key'].encode(),'u1').astype('i8')**np.arange(11,21)[:,None]
    f=sum(hog(x,(*spec[:6],d,*spec[7:])) for d in ds)
    code=compile(src,str(out),'exec')
    def one(im):
        env={'X':im}
        exec(code,env)
        return int(env['p'])
    pred=np.array([one(im) for im in x])
    assert (pred==(f@w.T).argmin(1)).all()
    print(out,len(src),(pred==y).sum(),flush=True)
