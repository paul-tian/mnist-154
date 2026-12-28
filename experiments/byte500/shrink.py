from compact import *
ar=np.load(sys.argv[1])
y=torch.tensor(ar['y_train'],device=dev,dtype=torch.long)
for i,hs in [(3,[54,42,36]),(0,[54,42,30]),(2,[30,24])]:
    f=data(ar['x_train'],specs[i])
    for h in hs:
        q,v=train(f,y,h,159,levels=0)
        print('val',i,h,v,flush=True)
        if v<9885:continue
        q,_=train(f,y,h,159,60000,levels=0)
        np.save(f'net{i}_{h}_0',q)
