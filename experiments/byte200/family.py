"""Candidate generators. X is a batch of uint8 images."""
from itertools import product
import numpy as np

def export(spec, key):
    assert len(key)==spec[-1] and all(32<=c<=126 and c not in (34,92) for c in key)
    style, power, basis, height, width, d = spec
    if style=='sk':
        s='i=c_[-14:14];X=X[i+14,(i.T+14+i*(i.T@X@i)//999999)%28];'
        return export(('g',power,basis,height,width,d),key).replace(b'd=gradient;',s.encode()+b'd=gradient;')
    image = 'X' if power == '1' else 'X**'+power
    if style=='g':
        pre='d=gradient;'
        a='X*d(d('+image+'))'
    else:
        pre='a,b=gradient('+image+');'
        a={'q':'[a*a,a*b,b*b]','h':'abs([a,b,a+b,a-b])','c':'[a*a,a*b,b*b,X]','r':'abs([a,b,a+b,a-b])**.5','m':'[a*a,a*b,b*b]/(1+hypot(a,b))','z':'[a*a,a*b,b*b]/(1+hypot(a,b))**.5'}[style]
    if basis=='fft':
        f=f'fft.irfftn({a}).T[:,:{width}].flat[:{d}]'
    else:
        pre+=f's=sin(c_[1:{height+1}]*r_[1:29]*{basis});'
        if style in ('z','m'):a='('+a+')'
        f=f'(s@{a}@s.T).T.flat[:{d}]'
    return ('from numpy import*;'+pre+'p=argmin([*b"'+key.decode()+'"]**c_[11:21]@'+f+')').encode()

def extract(x,spec):
    style,power,basis,height,width,d=spec
    out=[]
    for i in range(0,len(x),256):
        v=x[i:i+256].astype(float)
        if style=="sk":
            ii=np.arange(-14,14)
            shifts=(ii@v@ii)[:,None]*ii//999999
            v=np.take_along_axis(v, (np.arange(28)+shifts[:,:,None].astype(int))%28, 2)
        a,b=np.gradient(v**float(power),axis=(1,2))
        if style in ('g','sk'):
            z=v[:,None,None]*np.stack(np.gradient(np.stack([a,b],axis=1),axis=(1,2,3)),axis=1)
        elif style in ('h','r'):
            z=np.abs(np.stack([a,b,a+b,a-b],axis=1))
            if style=='r':z=np.sqrt(z)
        else:
            z=np.stack([a*a,a*b,b*b]+([v] if style=='c' else []),axis=1)
            if style in ('m','z'):z=z/(1+np.hypot(a,b))[:,None]**(1 if style=='m' else .5)
        if basis=='fft':
            u=np.fft.irfftn(z,axes=tuple(range(1,z.ndim)))
        else:
            s=np.sin(np.outer(np.arange(1,height+1),np.arange(1,29))*float(basis))
            u=s@z@s.T
        u=np.moveaxis(u.T,-1,0)[:,:,:width]
        out.append(u.reshape(len(v),-1)[:,:d])
    return np.concatenate(out)

def specs():
    for style,power,basis in product('gqhcrmz',['1','.7'],['fft','.11','.14']):
        if style=='g' and basis!='fft':continue
        channels={'g':6,'h':4,'r':4,'c':4}.get(style,3)
        for width in ([3,4,5] if basis=='fft' else [5]):
            d=width*width*channels if basis!='fft' else 99
            # Two preliminary families initially undercounted the parentheses.
            # Keep their original search grid for reproducibility, not the faulty length.
            limit=202 if style in ('z','m') and basis!='fft' else 200
            while len(export((style,power,basis,width,width,d),b'A'*d))>limit:d-=1
            yield (style,power,basis,width,width,d)
