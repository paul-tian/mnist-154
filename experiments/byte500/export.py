def code(s,key):
    d,n,a,w,g,p,m,h,b=s
    def fmt(v):return f'{v:g}'.replace('0.','.') if 0<abs(v)<1 else f'{v:g}'
    pre=f'from numpy import*;j=c_[:28];i=j-13.5;z=i*(i.T@X@i)/({m}*X.sum());r=j.T+int_(z//1);'
    pre+='u,v=gradient(X[j,r%28]*(1-z%1)+X[j,(r+1)%28]*(z%1));'
    t=f'c_[:{n}][:,:,None]'
    if b:t='('+t+'+'+fmt(b)+')'
    pre+='t='+t+('*2*pi/'+str(n) if n%2 else '*pi/'+str(n//2))+';'
    pre+=f's=exp(-(i.T-(c_[:{d}]-{fmt((d-1)/2)})*{fmt(a)})**2/{w});'
    pre+=f'f=s@(maximum(0,u*cos(t)+v*sin(t))**{g}/(1+u*u+v*v)**{fmt((g-p)*.5)})@s.T;'
    if h==0:pre+='f=log1p(f);'
    elif h!=1:pre+='f=f**'+fmt(h)+';'
    return pre+'p=argmin([*b"'+key+'"]**c_[11:21]@f.ravel())'
