import candidates as c
from golf import golf
import sys
c.data=c.np.load(sys.argv[1])
for tag in ['shape3','golf0','shape0','shape2']:
    spec=c.json.loads(c.Path(tag+'.json').read_text())['spec']
    c.code=golf if spec[0]==spec[1] else c.code
    if spec[0]!=spec[1]:
        from export import code
        c.code=lambda s,k:code(s,k).replace('maximum','fmax').replace('f.ravel()','f.flat').replace('i*(i.T@X@i)','i*i.T@X@i')
    c.trial(spec,'final_'+tag,60000,1023,16)
