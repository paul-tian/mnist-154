from pathlib import Path
import json
policies={}
for idx in (0,1):
    rows=json.loads(Path(f'm50000_{idx}_2.npz.json').read_text())
    policies[str(idx)]=min(row for row in rows if row[3]<=10240)
Path('selection.json').write_text(json.dumps({'validation':policies,'primary':min(policies,key=policies.get)},indent=2))
