from verify import *
x=np.load(sys.argv[1])['x_train']
for i,s in enumerate(specs):
    f=hog(x,s)
    print(i,f.shape[1],np.linalg.matrix_rank(f),np.linalg.matrix_rank(f-f.mean(1,keepdims=True)),flush=True)
