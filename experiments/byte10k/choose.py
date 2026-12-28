from emit import *
import json
for path in sys.argv[1:]:
    val=path.replace('m60000','m50000')
    rows=json.loads(Path(val+'.json').read_text())
    best=min(r for r in rows if r[3]<=10240)
    for gate in dict.fromkeys(['one',best[2]]):
        src=emit(path,gate)
        assert len(src)<=10240
        target=Path(path).stem+'__'+gate+'.py'
        Path(target).write_bytes(src.encode())
        print(target)
