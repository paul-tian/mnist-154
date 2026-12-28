def golf(s,key):
    d,n,a,w,g,p,m,h,b=s
    assert n==d 
    f=f'from numpy import*;j=c_[:28];i=j-13.5;z=i*i.T@X@i/X.sum()/{m};r=j.T+int_(z//1);z%=1;u,v=gradient(X[j,r%28]*(1-z)+X[j,(r+1)%28]*z);a=j[:{n}];t=a[:,None]*pi/{n//2};s=exp((i.T-a*{a}+{a*(d-1)/2:g})**2/-{w});p=argmin([*b"{key}"]**c_[11:21]@((s@(fmax(0,u*cos(t)+v*sin(t))**{g}/(1+u*u+v*v)**{(g-p)/2:g})@s.T)**{h:g}).flat)'
    if b:f=f.replace('pi/3;', 'pi/3+pi/12;')
    return f.replace('**0.','**.')
if __name__=='__main__':
    import candidates as c
    c.data=c.np.load(c.sys.argv[1])
    c.code=golf
    for i,s in enumerate([(6,6,4,5,8,.8,39,.3,0),(6,6,4,6,7,1,36,.3,0)]):
        print(len(golf(s,'a'*216)),flush=True)
        c.trial(s,'golf'+str(i),50000,1023,14)
