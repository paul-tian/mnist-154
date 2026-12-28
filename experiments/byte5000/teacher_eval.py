from common import *
m=teacher()
m.load_state_dict(torch.load('t50000.pt',weights_only=True))
m.eval()
x,y=data()
with torch.no_grad():
    preds=[]
    for i,j in [(0,0),(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]:
        preds.append(torch.cat([m(a.roll((i,j),(2,3))) for a in x[50000:].split(512)]))
        if len(preds) in (1,5,9):print('teacher val errors',len(preds),int((sum(preds).argmax(1)!=y[50000:]).sum()))
    print('parameter count',sum(p.numel() for p in m.parameters()))
