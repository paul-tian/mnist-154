from pathlib import Path
for name in ['final_shape0','final_shape2']:
    path=Path(name+'.py')
    src=path.read_text().replace(';u,v=',';z%=1;u,v=').replace('1-z%1','1-z').replace('*(z%1)','*z').replace('][:,:,None]','][:,None]').replace('c_[:5]','j[:5]').replace('c_[:6]','j[:6]').replace('-(i.T-(j[:6]-2.5)*3.6)**2/8','(i.T-j[:6]*3.6+9)**2/-8').replace('-(i.T-(j[:5]-2)*4.6)**2/16','(i.T-j[:5]*4.6+9.2)**2/-16').replace('f=s@','f=log1p(s@').replace('@s.T;f=log1p(f);','@s.T);')
    assert 'log1p' in src
    path.write_bytes(src.encode())
