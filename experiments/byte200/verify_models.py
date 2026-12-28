"""Run the self-contained submissions only. No weights are loaded from elsewhere."""
from pathlib import Path
import numpy as np
import json
from prepare import dataset
ar=dataset()
for row in json.loads(Path('scores.json').read_text()) + json.loads(Path('nets.json').read_text()):
    path=Path(row.get('program') or ('model_'+row['label']+'.py'))
    src=path.read_bytes()
    assert all(32<=c<=126 for c in src) and len(src)==row['bytes']
    code=compile(src,str(path),'exec')
    hits=0
    for i,(img,y) in enumerate(zip(ar['x_test'],ar['y_test'])):
        ns={'X':img}
        exec(code,ns)
        hits+=int(ns['p']==y)
    print(path, len(src), hits,flush=True)
    assert hits==row['test']
