from export5 import *
def mini(path,mode):
    ar=np.load(path)
    s=emit(path,mode>0)
    chars=s.split('rb"')[1].split('"])-35;')[0]
    co=[]
    for i in range(5):
        scale=ar[f's{i}']
        bias=ar[f'b{i}']
        z=np.rint(scale*1024).astype(int)+4096
        z[~ar[f'w{i}'].any(axis=(1,2,3))]=4096
        b=np.rint(bias*7).astype(int)+45
        assert min(b)>=0 and max(b)<91
        co.extend(np.column_stack([z%91,z//91,b]).ravel())
    key=(np.array(co)+35).astype('u1').tobytes().decode()
    s=s.replace(chars, key+chars[384:]).replace('b=a[:384].reshape(-1,2)@[1,91]-4096','b=a[:288].reshape(-1,3).T[:,:,None,None]').replace('a[384:]','a[288:]')
    s=s.replace('x*b[:d,None,None]/1024+b[d:d*2,None,None]/768','x*(b[0,:d]+91*b[1,:d]-4096)/1024+(b[2,:d]-45)/7').replace('b=b[2*d:]','b=b[:,d:]').replace('if h>3 and c>1','if 1<c and h>3')
    if mode==9:s=s.replace('[(0,0),(1,0),(-1,0),(0,1),(0,-1)]','ndindex(3,3)').replace('roll(X,(i,j)','roll(X,(i-1,j-1)')
    return s.replace('if 1<c and h>3','if h>3<c').replace('d,c,3,3))','d,c,3,3),optimize=True)')
if __name__=='__main__':
    for path in sys.argv[1:]:
        for mode in [0,1,9]:
            src=mini(path,mode)
            name=f'mini_{Path(path).stem}_{mode}.py'
            Path(name).write_bytes(src.encode())
            print(name,len(src))
