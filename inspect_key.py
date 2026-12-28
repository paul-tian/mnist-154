"""Test the sensitivity to one-byte edits, using training examples only."""
import numpy as np
from pathlib import Path
import csv
s=np.load('train.npz')
x=s['x']
y=s['y']
key=Path("key.bin").read_bytes()
w=np.frombuffer(key,dtype=np.uint8).astype('int64')
seeds=np.array([a for a in range(32,127) if a not in (34,92)])
c=(seeds[:,None]**np.arange(11,21,dtype=np.int64)).astype('float64')/2**63
z=x@c[np.searchsorted(seeds,w)]
# Character '@' (ASCII 64) raises to 0 in int64 for all ten exponents.
def hits(s):return int(np.sum(s.argmin(axis=1)==y))
zeroed=[hits(z-x[:,j,None]*c[np.searchsorted(seeds,w[j])]) for j in range(57)]
j=int(np.argmin(zeroed))
fixed=z-x[:,j,None]*c[np.searchsorted(seeds,w[j])]
table=[(int(a),chr(a),hits(fixed+x[:,j,None]*row)) for a,row in zip(seeds,c)]
print('1-based position:',j+1,'selected:',repr(key[j:j+1]),'train hits:',hits(z),'zeroed:',zeroed[j])
with open('one-byte.csv','w',newline='') as out:
 writer=csv.writer(out, lineterminator='\n');writer.writerow(['position_1_based','ascii','character','train_hits','selected'])
 for a,ch,k in sorted(table,key=lambda z:-z[2]):writer.writerow([j+1,a,ch,k,int(a==w[j])])
