"""Reproduce the literal classifier benchmark on macOS. Run in this directory."""
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

for key in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from prepare import SHA

MODEL = Path('m60000_0_2__48_all.py')

def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def predict(code, image):
    env = {'X': image}
    exec(code, env)
    answer = int(env['p']), 'q' in env
    env.clear()
    return answer

def summary(ns):
    a = np.array(ns) / 1e6
    return dict(n=len(a), mean_ms=a.mean(), median_ms=np.median(a),
                p95_ms=np.percentile(a, 95), p99_ms=np.percentile(a, 99))

def main():
    if sys.platform != 'darwin':
        raise SystemExit('This RSS measurement uses macOS byte units')
    if sys.argv[1] == '--memory':
        im = np.frombuffer(sys.stdin.buffer.read(), 'u1').reshape(28, 28)
        before = peak()
        code = compile(MODEL.read_bytes(), str(MODEL), 'exec')
        for _ in range(30):
            _, extra = predict(code, im)
        print(json.dumps(dict(extra=extra, before_bytes=before, peak_bytes=peak())))
        return
    archive = Path(sys.argv[1])
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    assert digest in Path('m60000_0_2.npz.scores').read_text()
    with archive.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == SHA
    with np.load(archive) as data:
        x,y = data['x_test'],data['y_test']
    code = compile(MODEL.read_bytes(),str(MODEL),'exec')
    for im in x[:100]:
        predict(code,im)
    rows = []
    cpu = time.process_time()
    start = time.perf_counter_ns()
    for index,im in enumerate(x):
        tick = time.perf_counter_ns()
        pred, extra = predict(code,im)
        rows.append((index,pred,int(extra),time.perf_counter_ns()-tick))
    elapsed = (time.perf_counter_ns()-start)/1e9
    cpu = time.process_time()-cpu
    high = peak()
    hits = int((np.array([r[1] for r in rows])==y).sum())
    assert hits==9969 and sum(r[2] for r in rows)==109
    memory=[]
    for flag in (0,1):
        i=next(r[0] for r in rows if r[2]==flag)
        for _ in range(3):
            raw=subprocess.check_output([sys.executable,__file__,'--memory'],input=x[i].tobytes())
            memory.append(dict(index=i,**json.loads(raw)))
    result=dict(model=MODEL.name,sha256=digest,bytes=MODEL.stat().st_size,
                cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                macos=platform.mac_ver()[0],python=platform.python_version(),numpy=np.__version__,
                correct=hits,wall_s=elapsed,cpu_s=cpu,images_s=len(x)/elapsed,
                full_peak_bytes=high,all_images=summary([r[3] for r in rows]),
                regular=summary([r[3] for r in rows if not r[2]]),
                extra=summary([r[3] for r in rows if r[2]]),memory=memory)
    with open('timings.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['test_index','prediction','extra_views','ns'])
        w.writerows(rows)
    Path('benchmark.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
