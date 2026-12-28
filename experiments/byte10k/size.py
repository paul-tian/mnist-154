from emit import *
from tempfile import NamedTemporaryFile
for sizes,k in [([16,16,20,24,24,28],4),([12,12,16,20,24,24],9),([16,16,24,24,32,32],3)]:
 a={'ks':[9,9,k,k,k,k,9]}
 c=1
 for j,d in enumerate(sizes+[10]):
    a[f'w{j}']=np.ones((d,c,3,3));a[f'b{j}']=a[f's{j}']=np.ones(d);c=d
 with NamedTemporaryFile(suffix='.npz') as f:
    np.savez(f.name,**a)
    for pol in ['one','100_5','100_9','100_all']:
        s=emit(f.name,pol)
        exec(s,{'X':np.zeros((28,28),'u1')})
        print(k,pol,len(s))
