"""From repo root: python benchmarks/measure.py mnist.npz > benchmarks/results.jsonl"""
import hashlib,json,os,platform,resource,subprocess,sys,time
from pathlib import Path
for var in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np

models = {
 'model154.py':9442,
 'experiments/basis46/run/independent.py':9346,
 'experiments/byte200/model_under200.py':9557,
 'experiments/byte200/model_all.py':9598,
 'experiments/byte500/final_shape0.py':9830,
 'experiments/byte500/avg_final_shape0.py':9831,
 'experiments/byte500/net2_30_0.py':9903,
 'experiments/byte200/low96_40_4.py':9903,
 'experiments/byte500/net2_48_1.py':9918,
 'experiments/byte5000/s60000_7_1_86_1.py':9961,
 'experiments/byte10k/m60000_0_2__one.py':9966,
 'experiments/byte10k/m60000_1_2__51_5.py':9958,
 'experiments/byte10k/m60000_0_2__48_all.py':9969,
}

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def infer(code,x):
    ctx={'X':x}
    exec(code,ctx)
    p=int(ctx['p'])
    ctx.clear()
    return p

def run(model,file):
    if file=='ram':
        images=np.frombuffer(sys.stdin.buffer.read(),dtype='u1').reshape(-1,28,28)
        baseline=rss()
        code=compile(Path(model).read_bytes(),model,'exec')
        for i in range(30):
            infer(code,images[i%2])
        return dict(before=baseline,peak=rss())
    with np.load(file) as data:
        x,y=data['x_test'],data['y_test']
    x.flags.writeable=False
    raw=Path(model).read_bytes()
    code=compile(raw,model,'exec')
    for im in x[:100]:infer(code,im)
    pred=[];ns=[]
    start=time.perf_counter_ns()
    for im in x:
        t=time.perf_counter_ns()
        pred.append(infer(code,im))
        ns.append(time.perf_counter_ns()-t)
    elapsed=(time.perf_counter_ns()-start)/1e9
    correct=int((np.array(pred)==y).sum())
    assert correct==models[model], (model,correct)
    return dict(path=model,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                hits=correct,seconds=elapsed,mean_ms=np.mean(ns)/1e6,
                median_ms=np.median(ns)/1e6,p95_ms=np.percentile(ns,95)/1e6,
                full_peak=rss())

if __name__=='__main__':
    if sys.platform!='darwin':sys.exit('ru_maxrss is measured in bytes on macOS')
    if len(sys.argv)==3:
        print(json.dumps(run(sys.argv[2],sys.argv[1])))
    else:
        archive=sys.argv[1]
        with open(archive,'rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()=='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
        pair=np.load(archive)['x_test'][[0,151]].tobytes()
        print(json.dumps(dict(cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),python=platform.python_version(),numpy=np.__version__,macos=platform.mac_ver()[0])))
        for model in models:
            def child(arg):
                return json.loads(subprocess.check_output([sys.executable,__file__,arg,model],input=pair))
            result=child(archive)
            result['rss_bytes']=[child('ram') for _ in range(3)]
            print(json.dumps(result),flush=True)
