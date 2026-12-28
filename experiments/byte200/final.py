"""Select compact finalists only by validation accuracy, then fit on 60k."""
from race import *
def decide():
    variants=[json.loads(Path(f'{i}.json').read_text()) for i in range(18)]
    variants=[r for r in variants if r['length'] <= 200]
    policies={'all':lambda r:True,'under200':lambda r:r['length']<200,
              'rank46':lambda r:r['rank']<=46,
              'chars46':lambda r:r['spec'][-1]<=46,
              'full46':lambda r:r['spec'][-1]==46 and r['rank']==46}
    picks={}
    for label,rule in policies.items():
        sel=max(filter(rule,variants),key=lambda r:(r['validation'],-r['length']))
        picks[label]=sel
    return picks
if __name__=='__main__':
    picks=decide()
    Path('selection.json').write_text(json.dumps(picks,indent=2))
    for label,choice in picks.items():
        print(label,choice['spec'],flush=True)
    with cf.ThreadPoolExecutor(8) as pool:
        for label,choice in picks.items():
            run(choice['spec'],'model_'+label,pool,steps=35,n=60000)
