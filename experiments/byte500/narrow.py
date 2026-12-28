from compact import *
ar=np.load(sys.argv[1])
y=torch.tensor(ar['y_train'],device=dev,dtype=torch.long)
f=data(ar['x_train'],specs[2])
for h in [26,22,18]:
    _,v=train(f,y,h,159,levels=0)
    print('val',2,h,v,flush=True)
    if v<9885:continue
    q,_=train(f,y,h,159,60000,levels=0)
    np.save(f'net2_{h}_0',q)
