from pathlib import Path
import sys
for a in sys.argv[1:]:
    s=Path(a).read_text()
    base='[(0,0),(1,0),(-1,0),(0,1),(0,-1)]'
    assert base in s
    for n,alt in [(9,'ndindex(3,3)'),(13,'ndindex(3,3)')]:
        text=s.replace(base,alt).replace('roll(X,(i,j)','roll(X,(i-1,j-1)')
        if n==13:text=text.replace('p=p+x','p=p+x*(1+4*(i==j==1))')
        Path(a[:-4]+str(n)+'.py').write_bytes(text.encode())
