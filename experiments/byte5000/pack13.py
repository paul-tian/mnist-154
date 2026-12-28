from export5 import *
def packed(path,mode):
    a=np.load(path)
    assert int(a['k'])==4
    w=np.concatenate([a[f'w{i}'].astype(int).ravel() for i in range(5)])
    bits=(((w+3)//2)[:,None]>>np.arange(2)&1).ravel()
    blocks=np.pad(bits,(0,-len(bits)%13)).reshape(-1,13)@2**np.arange(13)
    key=(np.column_stack([blocks%91,blocks//91])+35).astype('u1').tobytes().decode()
    src=emit(path,mode!=0)
    if mode in (9,13):
        src=src.replace('[(0,0),(1,0),(-1,0),(0,1),(0,-1)]','ndindex(3,3)').replace('roll(X,(i,j)','roll(X,(i-1,j-1)')
        if mode==13:src=src.replace('p=p+x','p=p+x*(1+4*(i==j==1))')
    before,rest=src.split('rb"',1)
    chars,after=rest.split('"])-35;',1)
    nb=len(chars)-len(w)//3
    suffix=after.split('.T.ravel();')[1]
    assert not key.endswith(chr(92))
    return before+'rb"'+chars[:nb]+key+'"])-35;'+after.split(';w=')[0]+f';w=((a[{nb}:].reshape(-1,2)@[1,91]>>c_[:13]&1).T.flat[:{len(bits)}].reshape(-1,2)@[2,4])-3;'+suffix
if __name__=='__main__':
    for path in sys.argv[1:]:
        for mode in [0,1,9,13]:
            src=packed(path,mode)
            name=f'packed_{Path(path).stem}_{mode}.py'
            Path(name).write_bytes(src.encode())
            print(name,len(src))
