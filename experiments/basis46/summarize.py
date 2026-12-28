import json
from pathlib import Path
for name in ['run','qr','strict']:
    r=json.loads(Path(name,'results.json').read_text())
    chosen,=[t for t in r['trials'] if t['selected']]
    print(name, 'selected',chosen, 'mean %', sum(t['test_correct'] for t in r['trials'])/400, 'size',r['bytes46'])
