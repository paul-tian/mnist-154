"""Focus on fewer stored symbols; choose once per size cap by validation only."""
from low import *
ar=np.load(sys.argv[1])
x=np.load('hog.npy')
y=ar['y_train']
settings=[(d,h,1) for d,h in [(64,64),(72,64),(80,56),(80,64),(80,80),(88,64),(96,64),(96,80),(112,64),(128,64),(128,80),(112,80)]]+[(80,40,4),(96,40,4),(96,48,4)]
def candidate(dhk):
    d,h,k=dhk
    key=train(x,y,d,h,k,50000)
    val=int((infer(x[50000:],d,h,k,key)==y[50000:]).sum())
    print(d,h,k,val,len(key),flush=True)
    return [d,h,k,val,len(key)]
with ThreadPoolExecutor(6) as pool:
    rows=list(pool.map(candidate,settings))
winners=[]
for cap in [1500,1900,2250,2800]:
    row=max((r for r in rows if r[4]<=cap),key=lambda r:(r[3],-r[4]))
    if row in winners:continue
    winners.append(row)
print('frozen choices',winners,flush=True)
for row in winners:
    d,h,k=row[:3]
    key=train(x,y,d,h,k,60000)
    name=f'low{d}_{h}_{k}.bin'
    Path(name).write_bytes(key)
    row.append(name)
test=hog(ar['x_test'])
for row in winners:
    pred=infer(test,*row[:3],Path(row[-1]).read_bytes())
    row.append(int((pred==ar['y_test']).sum()))
    print(row,flush=True)
Path('smaller_results.json').write_text(json.dumps(rows))
