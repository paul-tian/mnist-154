"""Render the learned 10-by-57 matrix. Run from the repository root."""
from pathlib import Path
import numpy as np

key = Path('reference/key.bin').read_bytes()
w = np.frombuffer(key, np.uint8).astype(np.int64) ** np.arange(11,21)[:,None]
w = w.astype(float) / 2**63
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
       '<rect width="1600" height="900" fill="#101927"/>']
def text(x,y,size,string,color='#f6f7fb',bold=400,mono=False):
    family = 'Menlo, monospace' if mono else 'Helvetica Neue, Helvetica, sans-serif'
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="{family}" font-size="{size}" font-weight="{bold}">{string}</text>')
text(90,87,29,'MNIST   /   INDEPENDENT REPRODUCTION', '#92a6c2',500)
text(90,210,96,'154 bytes',bold=700)
text(640,210,96,'94.42%', '#6aead5',700)
text(93,267,32,'NumPy inference code', '#d3ddeb')
text(644,267,32,'9,442 correct on 10,000 test images', '#d3ddeb')
text(90,369,36,'57 printable characters → 570 weights',bold=600)
text(1070,368,24,'− negative','#ff9f7d',500)
text(1258,368,24,'0','#92a6c2')
text(1320,368,24,'+ positive','#6aead5',500)
for k,row in enumerate(w):
    text(92,433+k*26,19,str(k),'#c2d5ef',400,True)
    for j,value in enumerate(row):
        start=np.array([44,56,77])
        end=np.array([106,234,213] if value>0 else [255,142,99])
        color='#%02x%02x%02x'%tuple(np.rint(start+(end-start)*abs(value)**.65).astype(int))
        svg.append(f'<rect x="{130+24*j}" y="{415+26*k}" width="21" height="23" rx="3" fill="{color}"/>')
text(130,719,24,'Rows = digits 0–9     /     Columns = 57 features     /     Signed int64 powers scaled by 2⁶³','#a7bdd9')
text(90,836,29,'github.com/paul-tian/mnist-154','#f6f7fb',500,True)
text(991,836,25,'Inspired by Miles Cranmer','#a7bdd9')
print(''.join(svg)+'</svg>')
