from learn import *
from export import code
from shape import hog
def trial(s,tag,n,seed,rounds):
    F=hog(data['x_train'],s)
    r=learn(F,data['y_train'],seed,rounds,n)
    src=code(s,r['key'])
    r.update(spec=s,length=len(src))
    print(tag,r['length'],r['train'],r['valid'],r['teacher'],flush=True)
    Path(tag+'.json').write_text(json.dumps(r))
    Path(tag+'.py').write_bytes(src.encode())
if __name__=='__main__':
    data=np.load(sys.argv[1])
    specs=[(6,5,3.6,8,8,.8,33,0,.25),(6,5,3.6,11,8,.8,41,0,0),(5,6,4.6,16,4,.5,38,0,.25),(6,6,3.9,6,8,1.4,36,.3,.25)]
    for i,s in enumerate(specs):trial(s,f'shape{i}',50000,1023,12)
